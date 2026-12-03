# 验证记录

日期：2026-12-03  
环境：Mac mini M6，macOS 27.2，Python 3.12，torch 2.15.0（MPS），PIL/numpy。  
仓库：`/Users/whu/workspace/ai_workspace/semantic-forcing-20261203`

## 1. 单元/集成测试

命令：

```bash
python -m unittest discover -s tests -v
```

结果：**18 tests, OK**。

覆盖点：
- `TextTokenizer` 特殊 token（`<duration>`/`</duration>`）不被拆词；
- TA-Tok encode/decode 形状、indices 范围、PSNR 有限；
- Planner 序列视觉块 84 token/块、标签只监督 assistant 段、扰动只改视觉位置、teacher-forced forward、自由生成 81 token/chunk；
- Renderer velocity/KV 形状、4-step 采样、flow 时间步、空间位置映射、记忆检索、compact KV 拼接、LoRA、DMD 代理损失；
- Rewriter 指代消解与四段结构；
- 端到端 stream（planner 路径 + GT token 消融路径）、LoRA checkpoint 加载往返。

## 2. 训练实测

### TA-Tok（300 step，batch 64）

```json
{"metrics": {"psnr": 20.680875142415363, "recall@1": 0.140625}}
```

训练曲线（节选）：
- step 1: loss 1.60, rec 1.16, contrastive 4.26, PSNR 9.35
- step 150: loss 0.47, rec 0.18, contrastive 2.80, PSNR 19.84
- step 300: loss 0.39, rec 0.15, contrastive 2.33, PSNR 20.99

说明：余弦码本 + 归一化 VQ 后，VQ loss 稳定在 0.001–0.003；未归一化版本在 75–300 step 间 VQ loss 升到 6–10（已修复）。

### Planner（1000 step，batch 8）

```json
{"metrics": {"teacher_forced_accuracy": 0.9665373017390569}}
```

自由生成（6 个验证样本，3 事件 × 2 chunk）：
- 带 CoT：token accuracy **0.9139**（首 chunk 0.9143 / 后续 0.9136）
- 无 CoT：token accuracy **0.9023**（首 chunk 0.9012 / 后续 0.9033）

CoT 样例（验证样本第 3 个事件）：
> the orange ball remains in the scene. a new orange ball appears and bounces. the environment stays unchanged.

与 300-step 版本相比，带 CoT 自由生成从 0.8707 提升到 0.9139，teacher-forced 从 0.9054 提升到 0.9665；CoT 仍比 no-CoT 高约 1.16 个百分点。

### Renderer 三阶段（2000/400/300 step 版本）

- Stage 1: loss 2.11 → 0.070（2000 step）
- Stage 2: loss 0.196 → 0.047（400 step）
- Stage 3: LoRA 流式长调 loss 0.232 → 0.101（300 step）

> 最终数值以 `runs/renderer/train_log.json` 为准。Stage 1 加入高噪声时间步采样（`t=1-u²`）和 x0 辅助损失；Stage 2 用确定性 Euler ODE 生成 teacher 轨迹；Stage 3 只训练 LoRA。

## 3. 端到端评测

命令：

```bash
python scripts/evaluate.py --num-samples 6 --device mps --out runs/eval
```

结果文件：`runs/eval/metrics.json`。

最终结果（1000-step planner + 2000/400/300 renderer）：

| 配置 | PSNR ↑ | 时序一致性（越低越稳） |
|---|---|---|
| full | **17.43** | 0.0489 |
| gt_tokens | **18.42** | 0.0519 |
| no_cot | **16.97** | 0.0455 |
| no_memory | **17.55** | 0.0473 |
| no_semantic | **13.38** | 0.0645 |

初版（400/200/150 step，未修语义特征）曾出现 full 15.19 / gt_tokens 15.08 / no_cot 15.22 / no_memory 15.28 / no_semantic 15.10，但**视觉验收发现生成画面只有噪声/色块**，定位到两个问题并修复：
1. `sample_4step` 每步重新注入随机噪声，改为确定性 Euler flow ODE；
2. `decode_features` 使用从未训练的 `feat_proj`，改为直接使用训练过的码本向量。

修复后重训，PSNR 全面上升；最终视觉验收以 `demo/comparison.png` 为准，已能看到可辨认的主体颜色/形状，没有只以 PSNR 断言。

消融解读：
- semantic conditioning 是最大贡献项（去掉后 PSNR 13.38，掉 4.05 dB，时序一致性也变差）；
- CoT 有正贡献（16.97 → 17.43）；
- memory 在本玩具规模下略低于 no-memory（17.43 vs 17.55），检索统计只有 1 次有效检索且 same_event=0，说明记忆模块还没在这个数据规模上学到收益；这是如实记录的负面结果，不是实现崩溃。

## 4. 视觉验收记录

- `demo/tokenizer_recon.png`：上排 GT 关键帧，下排 TA-Tok 重建。重建保留了主体颜色与大致形状，但边缘模糊（20 dB PSNR 的预期）。
- `demo/comparison.png`：上排 GT，下排流式生成。**修复前**生成排为噪声/色块，判定不合格；**修复后**下排依次为橙球、橙球、黄方块、黄方块、橙球、橙球，与 GT 的事件顺序、颜色、形状一致；主体边缘模糊、背景有纹理噪声，但结构可辨认。
- `demo/contact.png`：24 帧 8×3 拼图。第 1–8 帧橙球连续运动，第 9–16 帧黄方块，第 17–24 帧橙球回归；同一事件内位置连续、背景稳定，事件切换处形状变化但没有完全丢失结构。
- `demo/stream.gif`：24 帧流式 GIF，与 contact sheet 一致。

验收标准（自定）：
1. 背景应稳定，不能整屏噪声 —— **通过**（有轻微纹理噪声，但无整屏雪花）；
2. 主体颜色应与指令一致 —— **通过**（橙/黄与 GT 匹配）；
3. 同一事件内主体位置应连续移动 —— **通过**（contact sheet 连续）；
4. 事件切换时允许主体变化，但不应完全丢失结构 —— **通过**（球↔方块切换后主体仍在）。

结论：**视觉验收通过（玩具画质）**；画质不能与论文 480p/720p 相比，主体边缘模糊和纹理噪声是 32×32 + 小模型的已知限制。

## 5. 已知限制

- 32×32、4 帧/chunk、合成模板数据；PSNR 绝对值不能与论文的 480p/720p 比较。
- DMD 为代理损失，未训练 fake critic；Stage 2 默认 ODE 回归 + flow 正则。
- 未实现 CFG 3.5 与 TI2V clean first-frame 条件。
- Planner 是 192 维 6 层小模型，自由生成 91% token accuracy 是合成语料上的过拟合式指标，不代表真实开放指令泛化。
- Memory 在本规模下没有收益（no-memory 反而高 0.12 dB）；检索统计显示只有 1 次有效检索且 same_event=0，说明数据量/事件长度不足以让检索模块学到跨事件复用。
- DMD 只实现了 score-difference 代理，没有训练 fake critic；Stage 2 实际是 ODE 回归 + flow 正则。
- 未实现 CFG 3.5、TI2V clean first-frame、真实 480p/720p 渲染器。
