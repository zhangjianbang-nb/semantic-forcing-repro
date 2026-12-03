# 设计说明与论文差异

本文件记录复现时论文未完全展开、或微型规模下必须简化的地方。所有条目都对应可检查的代码或实验，不把假设写成论文事实。

## 1. TA-Tok 的连续语义特征

论文 Sec. 3.2 / Appendix B 说：renderer 消费的是“frozen TA-Tok reconstruction module 把预测 token 解码出的连续语义特征”。

本复现的 TA-Tok 是一个小型 VQ 自编码器。最初版本额外有一个 `feat_proj` 把码本向量投到 `semantic_dim`，但这个分支没有参与 tokenizer 的训练损失，等价于随机特征；视觉验收时生成画面只有色块/噪声，定位到该问题后改为直接使用**训练过的码本向量**（归一化后乘 `sqrt(latent_dim)`），renderer 的 `semantic_dim = latent_dim`。这是对“reconstruction module 暴露连续特征”的一个最小实现，不是官方 TA-Tok 的逐层特征。

## 2. DMD（分布匹配蒸馏）

论文 Appendix B 给出：
- Stage 2：先用 Stage-1 teacher 的 16K 条 ODE 轨迹做回归（3K iter，lr 5e-6），再在 5 s 自回归 rollout 上做 DMD（2K generator updates，generator lr 2e-6，fake critic lr 4e-7）；
- Stage 3：LoRA rank 256，3K steps，generator lr 1e-5，critic lr 2e-6，segment-wise DMD；
- Stage 2/3 generator:critic 更新比 1:5；teacher CFG 3.5，学生 CFG-free。

本复现：
- 实现了 `dmd_generator_loss`：用 `s_fake - s_real` 的分数差构造 x0 目标，是 DMD 梯度的**代理损失**；
- 默认 Stage 2 使用 teacher ODE 轨迹回归 + flow-matching 正则（论文 Stage 2 前半段），没有训练 fake-score critic；
- 默认 Stage 3 使用 LoRA + flow matching 的流式长调，没有跑 segment-wise DMD；
- 原因：在 32×32、6 层、单机 MPS 的规模下，fake critic 与 4-step 学生的分数估计噪声很大，DMD 目标不稳定；先把“三阶段接口、记忆上下文、LoRA、流式 rollout”跑通，比强行复刻 DMD 数值更有验证价值。
- 未实现 CFG（3.5）和 TI2V 的 clean first-frame 条件；微型合成数据全部是 T2V。

如果要在更大规模上补齐 DMD，需要：
1. 一个与 student 同构的 fake-score critic（输入 `x_t,t,text,sem,context`，输出 velocity/score）；
2. 在 student 自生成的 chunk 上做 denoising score matching 更新 critic；
3. 用 teacher 的 CFG score 与 critic score 的差更新 generator；
4. 保持 1:5 更新比和 4-step 采样。

## 3. Compact RoPE

论文 Eq. (4) 的 `C_i=[C_sink,C_mem,C_local]` 需要把来自不同历史位置的 KV 重新编号。本复现：
- `assemble_context` 把选中的 chunk 按 `[sink, mem, local...]` 顺序拼接；
- 每个 chunk 内位置 `0..255`，跨 chunk 用 `chunk_index * 256 + local_pos` 连续编号；
- 当前 chunk 的位置从 `len(selected_chunks)` 开始。
这与“compact RoPE reassignment”的意图一致；论文没有给出逐 token 的精确重排公式，因此这是一个显式假设。

## 4. 记忆检索下标

论文 Eq. (5) 写作 `j* = argmax_{j∈{2,...,i-w}} cos(sbar_i, sbar_j)`（1-based）。本复现用 0-based：
- 当前 chunk 下标 `i`；
- 候选 `1..i-w-1`（即排除 chunk 0 sink 和最近 `w` 个 local chunk）；
- `i <= w` 时不检索，只用 sink+local。
测试 `test_memory_retrieval_and_context` 覆盖了拼接后的 KV 长度与位置。

## 5. Planner 序列格式

论文 Appendix A：
- system/user/assistant 轮次；
- assistant 段先输出 ` thinking R^(m) </think>`，再输出 `<vstart><S2> 81 tokens <vend>`；
- 只在 assistant 的 reasoning/visual token 上算 CE；
- 视觉 token 输入以 p=0.1 替换为 top-16 余弦邻居，标签保持原 token；
- duration 条件是可选的。

本复现的 `build_sequence` 与 `generate_event` 按此实现。注意：`<vstart>`、`<S2>`、`<vend>` 本身是文本特殊 token，不属于 512 个视觉码本；测试中视觉 token 数按 81 计，分隔符不计入。

## 6. 数据

论文 EventVid 有 2.5M 单事件 + 245K 多事件视频，含事件边界、简洁指令、结构化 caption、context-dependent event-change reasoning。本复现用 `src/data.py` 生成同 schema 的合成数据：
- 3 个事件 × 2 个 chunk/事件；
- 颜色/形状/动作/环境模板；
- `instructions`、`captions`（`[Overall]/[Subject k]/[Environment]/[Camera]`）、`reasonings`、`event_ids`；
- 32×32 视频，16 fps，chunk=4 帧。

这能覆盖所有训练/推理路径，但不能代表真实视频的视觉复杂度。

## 7. 需要向外部确认的问题（记录）

实现时先在论文 Appendix A/B/F/H 中找答案；以下问题论文没有给出足够细节，已按上面的假设处理：

1. TA-Tok 的 reconstruction module 具体输出哪一层特征、是否归一化？——本复现用码本向量。
2. Compact RoPE 的精确重排规则（是否保留原绝对位置、是否对 sink 特殊处理）？——本复现用连续重编号。
3. DMD 中 fake critic 的初始化、噪声 schedule、CFG 与 score 的组合方式？——本复现只保留代理损失，默认不启用。
4. Planner 的 `<im_end>` 在无 duration 时是否总是输出？——本复现按 duration 是否存在决定。
5. 事件边界与 chunk 边界的对齐方式（一个事件恰好 2 个 chunk）？——合成数据固定 2 chunk/事件。

如果后续拿到官方实现或作者补充材料，应优先核对以上五点，而不是改动已经通过测试的接口。

补充记录：实现时尝试询问 ChatGPT，但本机只有 Playwright 的 headless Chromium，没有已登录的 ChatGPT 会话；没有绕过登录，也没有把论文内容发到未授权的第三方服务。上述问题按论文可见信息和最小实现假设处理，并在这里显式披露。
