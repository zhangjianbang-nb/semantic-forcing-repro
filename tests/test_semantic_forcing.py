"""Unit and integration tests for the miniature Semantic Forcing pipeline.

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DataConfig, PlannerConfig, RendererConfig, TextConfig, TokenizerConfig
from src.data import SyntheticEventDataset, corpus_texts
from src.inference import StreamConfig, StreamingSemanticForcing
from src.planner import SemanticPlanner
from src.renderer import (BidirectionalDiT, CausalDiT, apply_lora, assemble_context,
                          dmd_generator_loss, flow_target, retrieve_memory,
                          sem_query_positions, shifted_timesteps, token_positions)
from src.rewriter import PromptRewriter
from src.tatok import SemanticTokenizer, reconstruction_psnr
from src.text import TextTokenizer


def tiny_tokenizer_config() -> TokenizerConfig:
    return TokenizerConfig(
        image_size=36, grid=9, codebook_size=32, latent_dim=16, hidden_dim=16,
        text_dim=16, text_config=TextConfig(max_length=64, d_model=16, n_layers=1, n_heads=2),
    )


def tiny_renderer_config() -> RendererConfig:
    return RendererConfig(video_size=32, patch_size=4, chunk_frames=4, d_model=32,
                          n_layers=2, n_heads=2, semantic_dim=16, text_dim=16,
                          local_window=3, steps=4, lora_rank=4)


class TestTextTokenizer(unittest.TestCase):
    def test_special_tokens_survive_encoding(self):
        tok = TextTokenizer.from_texts(corpus_texts(DataConfig()))
        ids = tok.encode("a red ball moves <duration> 8 seconds </duration>")
        self.assertIn(tok.stoi["<duration>"], ids)
        self.assertIn(tok.stoi["</duration>"], ids)
        self.assertIn(tok.stoi["8"], ids)
        self.assertNotIn(tok.unk_id, ids)

    def test_round_trip(self):
        tok = TextTokenizer.from_texts(["a red ball moves to the right"])
        ids = tok.encode("a red ball moves to the right")
        self.assertEqual(tok.decode(ids), "a red ball moves to the right")


class TestSemanticTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text_tok = TextTokenizer.from_texts(corpus_texts(DataConfig()))
        cls.model = SemanticTokenizer(tiny_tokenizer_config(), len(cls.text_tok)).eval()
        cls.images = torch.randn(2, 3, 36, 36)

    def test_encode_decode_shapes(self):
        out = self.model(self.images, torch.randint(0, len(self.text_tok), (2, 16)),
                         torch.ones(2, 16, dtype=torch.bool))
        self.assertEqual(out["indices"].shape, (2, 81))
        self.assertEqual(out["recon"].shape, (2, 3, 36, 36))
        self.assertGreaterEqual(int(out["indices"].min()), 0)
        self.assertLess(int(out["indices"].max()), 32)
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_tokenize_and_features(self):
        tokens = self.model.tokenize(self.images)
        feats = self.model.decode_features(tokens)
        self.assertEqual(feats.shape, (2, 81, 16))
        self.assertTrue(torch.isfinite(feats).all())

    def test_psnr_is_finite(self):
        recon = torch.tanh(torch.randn(2, 3, 36, 36))
        self.assertTrue(torch.isfinite(reconstruction_psnr(recon, self.images)).all())


class TestPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.text_tok = TextTokenizer.from_texts(corpus_texts(DataConfig()))
        cls.tok = SemanticTokenizer(tiny_tokenizer_config(), len(cls.text_tok)).eval()
        cls.dataset = SyntheticEventDataset(DataConfig(), 2, True, seed=3)
        cls.tokens = cls.tok.tokenize(cls.dataset.samples[0]["keyframes"])
        cls.config = PlannerConfig(d_model=32, n_layers=2, n_heads=2, visual_vocab=32,
                                   visual_tokens_per_chunk=81, reasoning_max_tokens=3)
        cls.planner = SemanticPlanner(cls.config, len(cls.text_tok), cls.text_tok).eval()

    def test_sequence_labels_and_visual_blocks(self):
        seq = self.planner.build_sequence(self.dataset.samples[0], self.tokens,
                                          include_duration=True, perturb=False)
        ids, labels, visual = seq["input_ids"], seq["labels"], seq["visual_mask"]
        self.assertEqual(len(ids), len(labels))
        self.assertEqual(len(ids), len(visual))
        # 3 events x 2 chunks x (2 delimiters + 81 tokens + 1 vend) = 504 visual labels
        self.assertEqual(int(visual.sum()), 3 * 2 * 84)
        supervised = int(labels.ne(-100).sum())
        self.assertGreaterEqual(supervised, int(visual.sum()) + 3 * 2 + 3)
        self.assertTrue((labels[visual] != -100).all())
        # every actual visual token is in the visual vocabulary range
        token_mask = visual & (ids >= self.planner.visual_offset)
        self.assertEqual(int(token_mask.sum()), 3 * 2 * 81)
        self.assertTrue((labels[token_mask] >= self.planner.visual_offset).all())

    def test_perturb_only_visual_positions(self):
        seq = self.planner.build_sequence(self.dataset.samples[0], self.tokens,
                                          include_duration=True, perturb=False)
        self.planner.config.perturb_prob = 1.0
        pert = self.planner.build_sequence(self.dataset.samples[0], self.tokens,
                                           include_duration=True, perturb=True,
                                           codebook=self.tok.vq.codebook.weight.detach())
        visual = seq["visual_mask"]
        self.assertTrue(torch.equal(seq["input_ids"][~visual], pert["input_ids"][~visual]))
        self.assertFalse(torch.equal(seq["input_ids"][visual], pert["input_ids"][visual]))
        self.planner.config.perturb_prob = 0.1

    def test_teacher_forced_forward(self):
        seq = self.planner.build_sequence(self.dataset.samples[0], self.tokens,
                                          include_duration=True, perturb=False)
        out = self.planner(seq["input_ids"][None], seq["labels"][None])
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(out["logits"].shape[0], 1)

    def test_generate_event(self):
        context = [self.text_tok.stoi["<im_start>"], self.text_tok.stoi["system"],
                   self.text_tok.stoi["<im_end>"], self.text_tok.stoi["<im_start>"],
                   self.text_tok.stoi["assistant"]]
        out = self.planner.generate_event(context, 1, with_cot=False)
        self.assertEqual(len(out["visual_tokens"]), 1)
        self.assertEqual(len(out["visual_tokens"][0]), 81)
        self.assertTrue(all(0 <= t < 32 for t in out["visual_tokens"][0]))


class TestRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.config = tiny_renderer_config()
        cls.model = CausalDiT(cls.config).eval()
        cls.x = torch.randn(2, 3, 4, 32, 32)
        cls.text = torch.randn(2, 64, 16)
        cls.mask = torch.ones(2, 64, dtype=torch.bool)
        cls.sem = torch.randn(2, 81, 16)
        cls.t = torch.rand(2)

    def test_forward_and_kv(self):
        out = self.model(self.x, self.t, self.text, self.mask, self.sem)
        self.assertEqual(out["velocity"].shape, self.x.shape)
        kv = self.model.extract_kv(self.x, self.text, self.mask, self.sem)
        self.assertEqual(len(kv), self.config.n_layers)
        self.assertEqual(kv[0]["k"].shape, (2, 2, 256, 16))
        self.assertEqual(kv[0]["v"].shape, (2, 2, 256, 16))

    def test_sample_4step(self):
        x0 = self.model.sample_4step((1, 3, 4, 32, 32), self.text[:1], self.mask[:1], self.sem[:1])
        self.assertEqual(x0.shape, (1, 3, 4, 32, 32))
        self.assertTrue(torch.isfinite(x0).all())

    def test_flow_and_timesteps(self):
        x_t, v = flow_target(self.x, self.t)
        self.assertEqual(x_t.shape, self.x.shape)
        self.assertEqual(v.shape, self.x.shape)
        ts = shifted_timesteps(5.0, 4)
        self.assertAlmostEqual(ts[0], 1.0)
        self.assertAlmostEqual(ts[-1], 5.0 * 0.25 / (1 + 4 * 0.25))

    def test_positions(self):
        pos = token_positions(4, 8, 8, 2)
        self.assertEqual(int(pos[0]), 512)
        self.assertEqual(int(pos[-1]), 512 + 255)
        sem = sem_query_positions(4, 8, 8, 9)
        self.assertEqual(len(sem), 256)
        self.assertGreaterEqual(int(sem.min()), 0)
        self.assertLess(int(sem.max()), 81)

    def test_memory_retrieval_and_context(self):
        d = torch.randn(7, 16)
        d[2] = d[1]
        self.assertEqual(retrieve_memory(d, 6, 3), 1)
        archive = []
        for _ in range(5):
            archive.append([{"k": torch.randn(1, 2, 256, 16), "v": torch.randn(1, 2, 256, 16)}
                            for _ in range(self.config.n_layers)])
        kv, positions = assemble_context(archive, d[:6], 5, 3, 256)
        self.assertEqual(len(kv), self.config.n_layers)
        self.assertEqual(kv[0]["k"].shape[2], 5 * 256)
        self.assertEqual(len(positions), 5 * 256)
        self.assertEqual(int(positions[0]), 0)
        self.assertEqual(int(positions[-1]), 4 * 256 + 255)

    def test_lora_and_dmd(self):
        model = CausalDiT(self.config)
        n = apply_lora(model, 4)
        self.assertGreater(n, 0)
        out = model(self.x, self.t, self.text, self.mask, self.sem)
        self.assertEqual(out["velocity"].shape, self.x.shape)
        v_student = torch.randn_like(self.x)
        v_fake = torch.randn_like(self.x)
        v_real = torch.randn_like(self.x)
        loss = dmd_generator_loss(self.x, self.x, self.t, v_student, v_fake, v_real)
        self.assertTrue(torch.isfinite(loss))


class TestRewriter(unittest.TestCase):
    def test_reference_resolution_and_sections(self):
        rw = PromptRewriter()
        out = rw.rewrite([], "a red ball moves to the right")
        for section in ("[Overall]", "[Subject 1]", "[Environment]", "[Camera]"):
            self.assertIn(section, out)
        out2 = rw.rewrite(["a red ball moves to the right"], "it jumps up and down")
        self.assertIn("a red ball", out2)
        self.assertIn("jumps", out2)


class TestStreamingIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.text_tok = TextTokenizer.from_texts(corpus_texts(DataConfig()))
        cls.tok = SemanticTokenizer(tiny_tokenizer_config(), len(cls.text_tok)).eval()
        cls.dataset = SyntheticEventDataset(DataConfig(), 1, True, seed=5)
        cls.planner = SemanticPlanner(
            PlannerConfig(d_model=32, n_layers=2, n_heads=2, visual_vocab=32,
                          visual_tokens_per_chunk=81, reasoning_max_tokens=2),
            len(cls.text_tok), cls.text_tok).eval()
        cls.renderer = CausalDiT(tiny_renderer_config()).eval()
        cls.data_config = DataConfig()

    def _engine(self, **kwargs):
        cfg = StreamConfig(device="cpu", duration=8, seed=0, **kwargs)
        return StreamingSemanticForcing(self.tok, self.planner, self.renderer,
                                        self.text_tok, self.data_config, cfg)

    def test_stream_with_planner_and_gt_ablation(self):
        sample = self.dataset.samples[0]
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._engine(use_cot=False)
            result = engine.stream(sample["instructions"][:1], Path(tmp) / "planner")
            self.assertEqual(result["frames"].shape, (8, 32, 32, 3))
            self.assertTrue((Path(tmp) / "planner" / "stream.gif").exists())
            self.assertEqual(len(result["log"]), 2)

            engine = self._engine(use_planner=False, use_memory=False, use_cot=False)
            result = engine.stream(sample["instructions"], Path(tmp) / "gt", ground_truth=sample)
            self.assertEqual(result["frames"].shape, (24, 32, 32, 3))
            self.assertEqual(len(result["log"]), 6)
            self.assertTrue(all(item["retrieved"] is None for item in result["log"]))

    def test_checkpoint_roundtrip_with_lora(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            self.tok.save(ckpt / "tokenizer.pt", self.text_tok)
            self.planner.save(ckpt / "planner.pt")
            renderer = CausalDiT(tiny_renderer_config())
            apply_lora(renderer, 4)
            torch.save({"config": tiny_renderer_config().__dict__,
                        "state_dict": renderer.state_dict()}, ckpt / "renderer.pt")
            engine = StreamingSemanticForcing.load(
                ckpt, self.data_config, StreamConfig(device="cpu", duration=8, use_cot=False))
            self.assertTrue(any(".A.weight" in k for k in engine.renderer.state_dict()))
            result = engine.stream(["a red ball moves to the right"], ckpt / "out")
            self.assertEqual(result["frames"].shape, (8, 32, 32, 3))


if __name__ == "__main__":
    unittest.main()
