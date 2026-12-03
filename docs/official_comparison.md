# 官方 Semantic Forcing 实现对照（2026-12-04 核查）

论文：Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation  
arXiv 2611.41909。官方仓库：`https://github.com/KlingAIResearch/Semantic-Forcing`。

## 1. 官方仓库状态

2026-12-04 通过 GitHub API 核查 `main` 分支（commit `2610f91`）：

- 仓库只有两个文件：`.gitignore`（21 B）与 `README.md`（3,445 B）。
- 没有 `src/`、训练脚本、推理脚本、配置文件、权重、数据或示例。
- README 的 TODO 只有三项：`[x] Paper and project page`、`[ ] Data curation and annotation pipeline`、`[ ] EventVid dataset`；**没有“release code”条目**。
- 没有任何 release、tag 或分支包含代码。

结论：**官方尚未公开实现**，因此无法做行级 diff，也无法核对论文中超参数/损失权重/数据管线的真实取值。下面的“差异”是**论文规格 vs 本仓库复现**的对照，而不是官方代码 vs 本仓库。

## 2. 论文规格 vs 本复现

| 维度 | 论文 | 本复现 | 差异性质 |
|---|---|---|---|
| TA-Tok 语义 token 数 | K=81（9×9） | 81（9×9） | 一致 |
| 码本大小 | 65,536 | 512 | 规模缩小（显存/训练时间） |
| 关键帧分辨率 | 384×384 | 36×36 | 规模缩小 |
| Planner | Tar-7B，CoT + 事件边界 token | 192 维 / 6 层 / 4 头因果 Transformer | 结构同构，规模缩小 |
| 视觉 token 扰动 | p=0.1 替换为 top-16 余弦邻居 | 同左，只扰动视觉位置 | 一致 |
| 视觉块长度 | 84 token/chunk | 84 | 一致 |
| Renderer | Wan2.1-1.3B / Wan2.2-5B，4-step causal flow | 192 维 / 6 层 DiT，4-step Euler | 结构同构，规模缩小 |
| 条件注入 | 文本 + 语义联合 cross-attention、语义 RoPE | 同左 | 一致（微型宽度） |
| Stage 1 | 双向 DiT + 标准 flow matching | 同左，2,000 step，loss 2.11→0.070 | 一致 |
| Stage 2 | 因果注意力 + teacher ODE 轨迹回归，再 DMD | 因果蒸馏 400 step，loss 0.196→0.047；DMD 为**分数差代理**，非论文的分布匹配蒸馏 | 部分实现 |
| Stage 3 | 记忆上下文 + LoRA rank 256 + rolling rollout + segment DMD | LoRA 82 模块，300 step，loss 0.232→0.101；segment DMD 仍为代理 | 部分实现 |
| CFG | teacher joint text+semantic CFG 3.5；学生 CFG-free | **未实现 CFG** | 缺失 |
| 流式推理 | Planner 逐 chunk 生成，Renderer 并行消费，维护 sink/mem/local KV | `StreamingSemanticForcing.stream` 同构 | 一致 |
| 数据 | EventVid 2.5M 单事件 + 245K 多事件 | 合成 3 事件 × 2 chunk，字段 schema 对齐 | 规模/真实性差距大 |
| 训练硬件 | 32×A800 | 1×Apple M 系列（MPS） | 规模差距 |
| 评测 | NarraStream-Bench / VBench / VBench-Long / 人工 | 合成验证集：token accuracy、PSNR、时序一致性、消融 | 无法对齐论文数值 |

## 3. 本复现明确没做的部分

1. **CFG**：论文 teacher 用 joint text+semantic CFG 3.5，学生 CFG-free；本复现直接条件生成。
2. **真正的 DMD**：Stage 2/3 的 DMD 用分数差代理替代，不是论文的分布匹配蒸馏目标。
3. **记忆 KV 的收益**：复现中 no-memory 消融反而略好（17.55 vs 17.43 dB），与论文“记忆提升长程一致性”的结论方向不一致；已在 `docs/verification.md` 披露。
4. **TI2V / 图像条件**：论文支持文本+图像初始化，本复现只做文本条件。
5. **EventVid 规模**：没有 2.5M 事件数据，只有 3 个合成事件，因此不能复现论文的泛化/人工评测结论。

## 4. 已对齐且可验证的部分

- 序列格式：`[..., S_{i-1}, T^(m), R^(m), S_i, ...]`，视觉块 84 token，事件边界 CoT。
- TA-Tok：9×9 离散 token、码本与文本嵌入对齐、可解码回关键帧（PSNR 20.68 dB，Recall@1 14.06%）。
- Planner：teacher-forced 96.65%，自由生成 91.39%（CoT）/ 90.23%（无 CoT）。
- Renderer 三阶段：loss 曲线与论文阶段划分一致；4-step 采样时间步 `[1.0, 0.9375, 0.8333, 0.625]`。
- 流式循环：planner→renderer→KV 更新→下一 chunk；GT token 消融 E2E 18.42 dB vs 17.43 dB。
- 视觉验收：`demo/comparison.png` 与 `demo/contact.png` 已逐张检查，橙球→黄方块事件切换可辨认。

## 5. 结论

官方代码未发布，无法判断“实现细节差异”。就论文规格而言，本复现覆盖了方法主干（TA-Tok、Planner、三阶段 Renderer、流式推理、消融），但在**模型规模、数据规模、CFG、真 DMD、记忆机制收益**上明确缩水或缺失。论文数值不可直接对比；本复现的定位是“可运行、可测试的算法级迷你复现”，不是论文结果复刻。
