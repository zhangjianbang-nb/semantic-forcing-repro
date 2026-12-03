# 论文 → 代码 → 测试追溯表

论文：Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation  
arXiv 2611.41909。以下行号指论文正文/附录的公式或段落，代码路径相对仓库根目录。

| 论文位置 | 论文内容 | 本仓库实现 | 验证 |
|---|---|---|---|
| Sec. 3.2, Eq. (1) | Planner 对第 i 个 chunk 的语义 token 做自回归分解 `p(S_i|H_<i,T^(m))` | `src/planner.py: CausalTransformer / SemanticPlanner.forward` | `tests/test_semantic_forcing.py: test_teacher_forced_forward`；训练日志 teacher-forced accuracy 96.65% |
| Sec. 3.2, TA-Tok | 关键帧 → K=81 个空间结构化离散 token，码本与文本嵌入对齐 | `src/tatok.py: SemanticTokenizer.encode / VectorQuantizer` | `test_encode_decode_shapes`（indices [B,81]）；PSNR 20.68 dB；Recall@1 14.06% |
| Sec. 3.2, CoT | 事件边界处插入 `R^(m)`：`[... S_{i-1}, T^(m), R^(m), S_i ...]` | `src/planner.py: build_sequence / generate_event` | `test_sequence_labels_and_visual_blocks`（视觉块 84 token）；`test_generate_event` |
| Appendix A, perturbation | 输入视觉 token 以 p=0.1 替换为 top-16 余弦邻居，标签不变 | `src/planner.py: perturb_visual_tokens` | `test_perturb_only_visual_positions`（只改视觉位置，非视觉位置逐 token 相等） |
| Appendix A, duration | 可选 duration 条件 `<duration> ... </duration>` | `src/planner.py: build_sequence`；`src/text.py: token_strings` 保留特殊 token | `test_special_tokens_survive_encoding`；序列标签测试 |
| Sec. 3.3, Eq. (2) | Renderer 条件 `p(V_i|S_i, T~^(m), C_i)` | `src/renderer.py: CausalDiT.forward`；`src/inference.py: stream` | `test_forward_and_kv`；`test_stream_with_planner_and_gt_ablation` |
| Sec. 3.3, Eq. (3) | Prompt Rewriter `T~^(m)=P(T^(1..m))` | `src/rewriter.py: PromptRewriter.rewrite` | `test_reference_resolution_and_sections` |
| Sec. 3.3, Eq. (4) | `C_i=[C_sink, C_mem, C_local]` | `src/renderer.py: assemble_context` | `test_memory_retrieval_and_context`（5 个 chunk 的 KV 拼接、compact 位置） |
| Sec. 3.3, Eq. (5) | `j* = argmax cos(sbar_i, sbar_j), j∈{2,...,i-w}` | `src/renderer.py: retrieve_memory` | `test_memory_retrieval_and_context`；`scripts/evaluate.py: retrieval_stats` |
| Appendix B, Eq. (S1)-(S2) | 文本+语义联合 cross-attention，语义 token 投影到 DiT hidden，语义 RoPE | `src/renderer.py: CrossAttention` | `test_forward_and_kv`；`test_sample_4step` |
| Appendix B, flow shift | 4-step nominal `[1000,750,500,250]`，shift 5.0 → `[1.0,0.9375,0.8333,0.625]` | `src/renderer.py: shifted_timesteps`；`sample_4step` 用确定性 Euler ODE | `test_flow_and_timesteps`（首末时间步） |
| Appendix B, Stage 1 | 双向 DiT + 标准 flow matching，逐 chunk 语义/事件文本条件 | `scripts/train_renderer.py: train_stage1`；`src/renderer.py: BidirectionalDiT` | 训练日志 loss 2.11 → 0.070（2000 step） |
| Appendix B, Stage 2 | 因果注意力替换 + 从 Stage-1 teacher 的 ODE 轨迹回归（3K iter, lr 5e-6）；随后 DMD（2K updates） | `scripts/train_renderer.py: train_stage2`；`teacher_targets` 生成 teacher 4-step 轨迹；`dmd_generator_loss` 提供 DMD 分数差代理 | 训练日志 loss 0.196 → 0.047（400 step）；`test_lora_and_dmd` |
| Appendix B, Stage 3 | `C_i` 记忆上下文 + LoRA rank 256 + 长序列 rolling rollout，segment-wise DMD | `scripts/train_renderer.py: train_stage3`；`apply_lora` / `lora_parameters` | 训练日志 82 个 LoRA 模块，loss 0.232 → 0.101（300 step）；`test_lora_and_dmd` |
| Appendix B, CFG | 真值 teacher 用 joint text+semantic CFG 3.5；学生 CFG-free | 未实现 CFG（微型模型直接条件生成） | `docs/design_notes.md` 显式记录 |
| Algorithm 1 | Planner 逐 chunk 生成 → renderer 立即消费 → 维护 sink/mem/local KV → 4-step 采样 | `src/inference.py: StreamingSemanticForcing.stream` | `test_stream_with_planner_and_gt_ablation`（planner 路径 + GT token 消融路径） |
| Appendix F | NarraStream-Bench 语义一致性、VBench/VBench-Long、人工对齐 | 合成验证集：token accuracy、PSNR、时序一致性、消融 | `scripts/evaluate.py`；`runs/eval/metrics.json` |
| Appendix H | Qwen3.5-2B prompt rewriter，输出 `[Overall]/[Subject k]/[Environment]/[Camera]` | `src/rewriter.py` 确定性规则版 | `test_reference_resolution_and_sections` |
| Appendix N | EventVid 2.5M 单事件 + 245K 多事件，事件边界/指令/结构化 caption/CoT | `src/data.py: SyntheticEventDataset`，3 事件 × 2 chunk，同字段 schema | 所有训练/推理脚本使用同一数据类 |

## 关键数值对照

| 量 | 论文 | 本复现 |
|---|---|---|
| 语义 token 数 K | 81（9×9） | 81（9×9） |
| 码本大小 | 65,536 | 512 |
| 关键帧分辨率 | 384×384 | 36×36 |
| chunk 时长 | 0.5 s | 4 帧（合成数据 16 fps 下 0.25 s） |
| 视频分辨率 | 480p/720p | 32×32 |
| Renderer 宽度/层数 | Wan2.1-1.3B / Wan2.2-5B | 192 / 6 |
| Planner | Tar-7B | 192 / 6 / 4 heads |
| 训练 GPU | 32×A800 | 1×Apple M-series (MPS) |
