# Semantic Forcing 微型复现（单机 Apple Silicon）

论文：**Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation**  
arXiv：<https://arxiv.org/pdf/2611.41909>  
仓库：<https://github.com/zhangjianbang-nb/semantic-forcing-repro>

本仓库是论文的**独立微型复现**：没有参考官方源码，只依据论文正文与附录实现算法结构；所有模型、数据、训练规模都缩小到可在单台 Mac（MPS）上完整跑通、检查与复现。

## 实现了什么

| 论文组件 | 本仓库实现 |
|---|---|
| TA-Tok：关键帧 → 9×9 离散语义 token，码本与文本嵌入对齐 | `src/tatok.py`：卷积 VQ 自编码器 + 余弦码本 + 文本对比/对齐损失 |
| 自回归语义 Planner：指令/CoT/视觉 token 交错，仅监督 assistant 段 | `src/planner.py`：因果 Transformer、序列构造、CoT 生成、duration 条件、top-16 邻居扰动 |
| 流式 Renderer：文本+语义联合 cross-attention、chunk 级因果 KV | `src/renderer.py`：DiT block、Eq. (S1)-(S2) 联合注意力、4-step flow 采样 |
| 语义引导记忆：`C_i=[C_sink, C_mem, C_local]`、compact RoPE | `src/renderer.py: assemble_context / retrieve_memory` |
| Prompt Rewriter：历史指令 → 自包含结构化描述 | `src/rewriter.py`：主体/环境/相机记忆与指代消解 |
| 三阶段训练：双向语义适配 → 因果蒸馏 → 记忆 LoRA 长调 | `scripts/train_renderer.py` |
| Algorithm 1 流式交互推理 | `src/inference.py: StreamingSemanticForcing.stream` |
| 消融：w/o planner、w/o CoT、w/o memory、w/o semantic | `scripts/evaluate.py` |

## 结果速览

### 组件训练

| 组件 | 指标 | 数值 |
|---|---|---|
| TA-Tok | 验证集重建 PSNR | **20.68 dB** |
| TA-Tok | 图像→文本 Recall@1（batch 64，随机 1.56%） | **14.06%** |
| Planner | teacher-forced token accuracy（1000 step） | **96.65%** |
| Planner | 自由生成 token accuracy（带 CoT / 无 CoT） | **91.39% / 90.23%** |
| Renderer Stage 1 | flow-matching loss（2000 step） | 2.11 → **0.070** |
| Renderer Stage 2 | ODE 回归 + flow 正则 loss（400 step） | 0.196 → **0.047** |
| Renderer Stage 3 | LoRA 流式长调 loss（300 step） | 0.232 → **0.101** |

### 端到端评测（6 个验证样本，3 事件 × 2 chunk）

| 配置 | PSNR ↑ | 时序一致性（相邻帧平均差，越低越稳） |
|---|---|---|
| full（planner + CoT + memory + semantic） | **17.43** | 0.0489 |
| ground-truth semantic tokens | **18.42** | 0.0519 |
| w/o CoT | **16.97** | 0.0455 |
| w/o memory | **17.55** | 0.0473 |
| w/o semantic | **13.38** | 0.0645 |

> 注：这是 32×32、4 帧/chunk、3 事件的玩具规模；PSNR 的绝对数值不能与论文的 480p/720p 结果比较。消融结论只在这个合成验证集上成立：semantic conditioning 贡献最大（去掉后 PSNR 掉 4.05 dB），CoT 有正贡献，memory 比 no-memory 低 0.12 dB（17.43 vs 17.55），说明小数据上检索记忆还没学到收益。完整数值在 `runs/eval/metrics.json`。

### 可视化

- `demo/stream.gif`：Planner 逐 chunk 生成 → Renderer 流式渲染的 24 帧 GIF
- `demo/comparison.png`：上排 ground truth、下排生成结果的 6 个 chunk 对比
- `demo/contact.png`：24 帧按 8×3 拼图，检查事件切换与帧间稳定性
- `demo/stream_log.json`：每个 chunk 的指令、改写文本、CoT、记忆检索下标

视觉验收（2026-12-03，逐张看过）：`comparison.png` 下排依次为橙球、橙球、黄方块、黄方块、橙球、橙球，与上排 GT 的事件顺序/颜色/形状一致；主体边缘有模糊和纹理噪声，但不再是修复前的纯噪声/空白。`contact.png` 显示同一事件内主体连续、背景稳定，事件切换处允许形状变化。这个结论只针对合成玩具数据，不代表论文 480p/720p 的画质。

## 快速开始

环境（本机已验证，无需安装新包）：

```bash
/Users/whu/workspace/servers/diffusion-qwen35-4b/.venv/bin/python --version
# Python 3.12 + torch 2.15 (MPS) + PIL + numpy
```

训练全流程：

```bash
python scripts/train_tokenizer.py --steps 300 --batch-size 64
python scripts/train_planner.py  --steps 1000 --batch-size 8
python scripts/train_renderer.py --stage1-steps 2000 --stage2-steps 400 --stage3-steps 300
```

评测与消融：

```bash
python scripts/evaluate.py --num-samples 6 --device mps
```

生成 demo：

```bash
python scripts/stream_demo.py --out demo --device mps --visual-temperature 0.7
```

测试：

```bash
python -m unittest discover -s tests -v
# 18 tests, all pass
```

> `runs/`（tokenizer/planner/renderer 权重、训练日志、评测中间帧）不入库；按上面三条训练命令可在本机重新生成。仓库只保留源码、测试、文档和最终 demo 资产。

## 目录

```
src/
  config.py      微型配置（9×9 grid、512 码本、192 维、6 层）
  data.py        事件中心合成视频语料（3 事件 × 2 chunk，32×32）
  text.py        词级 tokenizer + 小型文本编码器
  tatok.py       TA-Tok 风格语义分词器
  planner.py     自回归语义 Planner
  renderer.py    因果 DiT Renderer + 记忆 + LoRA + DMD 损失
  rewriter.py    Prompt Rewriter
  inference.py   Algorithm 1 流式推理与消融开关
scripts/
  train_tokenizer.py
  train_planner.py
  train_renderer.py
  evaluate.py
  stream_demo.py
tests/
  test_semantic_forcing.py
docs/
  paper_traceability.md   论文公式/章节 → 代码 → 测试
  verification.md         实测日志、断言、视觉验收
  design_notes.md         与论文的差异、DMD 简化说明
```

## 与论文的规模差异（重要）

| 项目 | 论文 | 本复现 |
|---|---|---|
| Planner | Tar-7B / Qwen2.5-7B-Instruct | 192 维、6 层、4 头因果 Transformer，从零训练 |
| TA-Tok | SigLIP2，384×384，65,536 码本，3 个空间尺度 | 36×36，9×9 grid，512 码本，单尺度 |
| Renderer | Wan2.1-1.3B / Wan2.2-5B | 192 维、6 层 DiT，32×32、4 帧/chunk |
| 训练数据 | EventVid 2.5M 单事件 + 245K 多事件 | 合成事件语料（颜色/形状/动作/环境模板） |
| 训练算力 | 32×A800，三阶段含 DMD | 单机 MPS，分钟级 |
| DMD | 真 fake-score critic + 真 score | 提供 `dmd_generator_loss` 分数差代理；默认 Stage 2 用 ODE 回归 + flow 正则，未训练 fake critic（见 `docs/design_notes.md`） |
| 评测 | NarraStream-Bench、VBench、VBench-Long、人工 | 合成验证集 PSNR、时序一致性、token accuracy、消融 |

因此本仓库验证的是**算法结构与训练/推理路径可运行、可检查**，不是论文的生成质量或 benchmark 数值。

## 声明

- 2026-12-04 核查官方仓库 `KlingAIResearch/Semantic-Forcing`：`main` 仅有 README 与 `.gitignore`，未发布代码/数据/权重，无法逐行对照；论文规格与本复现的差异见 `docs/official_comparison.md`。论文中未写明的细节在 `docs/design_notes.md` 中显式记录为假设。
- 所有训练/评测命令均可复现；随机种子固定。
- 可视化交付前已人工查看 `demo/comparison.png`（见 `docs/verification.md` 的视觉验收记录）。
