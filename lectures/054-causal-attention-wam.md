# 第054讲｜因果注意力与训练期未来监督：WAM 如何不看未来而学习未来？

2026-12-06 · WAM / VLA / Transformer · 难度：4/5

**前置：** 第007讲 Flow Matching、第012讲 Latent Dynamics、第030讲决策充分性、第053讲梯度冲突。

## 1. 热点事件 → 理论机制 → 科研启示

2026年12月3日，香港中文大学 MMLab 等机构的 Dongming Wu 等作者公开预印本 [Next-WAM](https://arxiv.org/abs/2612.05971)。同期（12月2日）[MemE-WAM](https://arxiv.org/abs/2612.03426) 也探索训练期额外的潜在转移监督。两项工作提示：预测未来的训练信号与部署时显式生成未来是两个独立的设计选择。

Next-WAM 用不同 Transformer 专家承担理解、视觉生成和动作生成，通过结构化注意力交互，动作推理时不生成未来图像。本文关注如何用注意力可达性保证这一性质，而非再次讨论世界模型的决策充分性。

[作者原始架构图 Figure 2（CC BY 4.0）](https://arxiv.org/html/2612.05971v1/method.png)；[原文 Figure 3 注意力掩码](https://arxiv.org/html/2612.05971v1#S3.SS2)。以下数学证明与算例为教学推导，不是论文提出的新定理。

## 2. 理论起源与学术谱系

2009年，Vladimir Vapnik 与 Akshay Vashist 在 Neural Networks 共同发表 Learning Using Privileged Information（LUPI），研究训练期间可用但测试期间不可用的信息。2017年，Ashish Vaswani、Noam Shazeer、Niki Parmar 等合作提出 Transformer，以掩码约束自回归信息流。上述五人的关系均为论文可核实的共同作者关系，不推断师承。Next-WAM 的训练期未来监督与 LUPI 有思想上的联系，但不是经典 SVM+ 的直接应用。

## 3. 数学推导：注意力掩码与信息流

令历史与指令为 $C_t$，未来图像潜变量为 $F_t$，带噪动作块为 $A_{t,\tau}$。机器人部署时只有 $C_t$、本体状态和自行采样的动作噪声可用。

标准缩放点积注意力为

$$U=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.$$

对查询 $i$、键 $j$，允许读取时 $M_{ij}=0$，禁止读取时 $M_{ij}=-\infty$。因此被屏蔽的权重严格为零。下面是教学简化掩码，1表示允许，行是查询、列是键；C 内部真实文本仍需因果掩码。

| 查询 / 键 | C（当前上下文） | F（未来） | A（动作） |
|---|---:|---:|---:|
| C | 1 | 0 | 0 |
| F | 1 | 1 | 0 |
| A | 1 | 0 | 1 |

仅屏蔽 A 直接读取 F 并不够。若 C 可以读取 F，第二层的 A 仍可能通过 C 间接获得未来信息。设 $B_{ij}=1$ 表示允许 j 向 i 传递信息，包含残差自环，则第 L 层的潜在依赖由布尔矩阵乘法 $B^L$ 描述。无泄漏的充分条件为

$$(B^\ell)_{AF}=0,\quad \ell=1,\ldots,L.$$

证明：初始 C、A 不依赖 F；若第 l 层 C、A 不依赖 F 且下一层只读取 C、A（其中 C 只读取自身），则逐 token 的 FFN、归一化及残差也不引入 F。归纳可得最终动作输出不依赖 F。前提是所有跨 token 运算均满足该结构，且输入编码、位置和归一化没有其他未来泄漏。

## 4. 为什么屏蔽未来仍能改善动作？

设上下文编码器参数为 $\theta_c$，动作、未来预测头分别为 $\theta_a,\theta_f$。对任一干净目标 x，取高斯噪声 $\epsilon$，定义

$$x_\tau=(1-\tau)x+\tau\epsilon,\qquad u=\epsilon-x.$$

动作和图像各自回归速度。简化联合损失（文本项采用负对数似然）为

$$\mathcal L=\mathcal L_a+\lambda_f\mathcal L_f+\lambda_r\mathcal L_r.$$

虽然动作前向不读取未来目标，未来分支可以读取当前上下文，因此其损失可以更新被动作分支使用的参数：

$$\nabla_{\theta_c}\mathcal L=\nabla_{\theta_c}\mathcal L_a+\lambda_f\nabla_{\theta_c}\mathcal L_f+\lambda_r\nabla_{\theta_c}\mathcal L_r.$$

这是训练期的梯度传递，不是推理时的 token 传递。未来监督可能使共享表示更关注物体运动，但也可能导致梯度冲突（见053讲）。若完全冻结上下文且各头互不共享、没有其他梯度路径，未来损失就不能通过此机制改善动作头。

## 5. 数值算例：隐藏的信息泄漏

教学假设：当前标量特征 C=2，未来 F=10，动作 token A=0；忽略残差与 FFN，令每个查询的允许键具有相同权重。错误掩码让 C 读取 C、F，而 A 只读取 C、A。第一层 C=6、A=1；第二层 A=(6+1)/2=3.5。正确掩码令 C 只读取自身，则第一层 C=2、A=1，第二层 A=1.5。虽然两种掩码均禁止 A 直接读取 F，错误掩码仍让动作结果依赖真实未来。

推理效率算例：上下文 1024 tokens、未来 256 tokens、动作 32 tokens。若使用稠密全注意力，训练总 token 数 1312；移除未来后为1056，注意力分数矩阵元素数减少约35.2%。若上下文也不读取动作，则可在固定上下文下复用每层 K/V，每次动作积分只计算约 $32(1024+32)=33792$ 个分数（每头）。这只是注意力部分的规模估计，不能直接换算整模型 GPU 延迟或显存。

## 6. 工程变量与控制闭环

| 变量 | 工程来源 | 单位 |
|---|---|---|
| C | 相机历史、指令、子任务 | px / tokens |
| F | 训练轨迹未来帧的 VAE latent | 模型归一化尺度 |
| A | 关节或末端动作块 | rad / m（解归一化后） |
| tau | Flow Matching 噪声时间 | 无量纲 |
| H、E | 预测长度、执行前缀长度 | 控制步 |
| T | 端到端推理墙时 | ms |

训练读取完整示教轨迹，按掩码联合优化；部署读取截至当前的观测，生成或更新子任务文本，缓存当前上下文 K/V，从噪声积分得到动作块，执行安全检查后的前缀，再采集观测并刷新缓存。噪声积分步数不等于实际控制步数。底层关节限位、碰撞及力限制独立运行。

```python
# Teaching pseudocode: group-level mask and invariance test
# order: C, F, A; rows=query, columns=key
allow = [[1, 0, 0], [1, 1, 0], [1, 0, 1]]
mask = expand_to_token_mask(allow, lengths)
model.eval()
with no_grad():
    y1 = model.action(C, F, A_noise, mask)
    y2 = model.action(C, permute_batch(F), A_noise, mask)
    y3 = model.action_without_future(C, A_noise)
    assert allclose(y1, y2, atol=1e-5)
    assert allclose(y1, y3, atol=1e-5)
# Fix positions, noise levels and random seeds; allow FP error.
```

上述测试须在关闭 dropout、固定动作噪声与位置编号时运行。实际还应检查每层中间表示和动作对未来输入的 Jacobian；有限次测试不能取代结构性证明。

## 7. 前沿论文案例：Next-WAM（2026-12-03）

[原文](https://arxiv.org/html/2612.05971v1) Table 2–3、Figure 5：LIBERO 四套件各10个任务，每任务50次 rollout。两种方法均未使用额外具身预训练（不等于没有通用预训练）。作者报告：

| 指标 | Fast-WAM | Next-WAM | 差值（pp） |
|---|---:|---:|---:|
| LIBERO 平均 | 97.6% | 98.4% | +0.8 |
| LIBERO-Plus 平均 | 51.5% | 72.5% | +21.0 |
| 相机扰动 | 16.4% | 63.6% | +47.2 |
| 观测噪声 | 37.7% | 73.3% | +35.6 |

同架构消融：移除未来图像损失后 LIBERO 平均为96.4%，低于默认98.4%（+2.0 pp）；Long 套件93.2%对97.0%。先生成未来再用逆动力学预测动作的 IDM 变体为97.3%。Appendix F 单 RTX 4090、BF16、batch=1 的累计优化将20步推理由1965.98 ms降至201.64 ms，进一步减至10步为168.29 ms。后者包含积分步数变化，不是仅掩码的加速收益。真机两类任务每设置10次测试，证据规模有限。架构、预训练骨干和训练配置同时变化，跨模型差值不能单独归因于掩码；作者未证明严格物理因果模型或安全保证。

## 8. 可复现科研实验与公平 baseline

建议用同一 WAM backbone 和相同数据做四组对比：A 仅动作损失；B 动作+未来损失且无泄漏掩码；C B 但冻结/阻断未来到上下文的梯度；D 先预测未来再生成动作。另设错误掩码仅作为离线泄漏诊断，不作为可部署结果。注意 B 的“无泄漏”表示阻止所有未来到动作的路径，而不是去掉掩码。

固定 checkpoint 初始化、训练样本、动作维度、训练种子、H/E、控制周期；分别进行等步数与等 GPU-hours 比较。报告 LIBERO/Plus SR、最差任务 SR、图像损失、未来打乱前后动作差、峰值显存、推理 p50/p95 和完整任务墙时。研究问题：未来监督的收益来自动态表征，还是来自语义/视觉预训练与额外优化？可用时序打乱的未来目标（保持边际图像分布）作负对照，隔离时序信息贡献。

## 9. 常见误区与课后题

误区：掩码只检查最后一层；把训练期监督等同于部署期预测规划；将缓存的注意力开销等同于完整端到端延迟。未来帧来自行为策略，不自动等价于对任意候选动作的反事实预测。

1. 若 A 不读 F，但 C 读 F，为什么两层后仍可泄漏？答案：存在 F→C→A 路径。
2. 若上下文完全冻结且两头参数独立，未来损失能否通过共享表示改善动作？答案：不能通过该梯度机制。
3. 若动作分支只改变去噪步数，是否能把所有延迟收益归因于掩码？答案：不能，须单因素消融。

## 10. 参考文献与进度

- Vapnik & Vashist, 2009, [LUPI](https://doi.org/10.1016/j.neunet.2009.06.042).
- Vaswani et al., 2017, [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Wu et al., 2026, [Next-WAM](https://arxiv.org/abs/2612.05971).
- Wang et al., 2026, [MemE-WAM](https://arxiv.org/abs/2612.03426).

进度：051–060 周期 4/10。已核对仓库001–053讲标题，未发现直接重复；不能保证历史转录缺失段落无重合。今日核心收获：训练时可以学习未来，但部署时的每条信息路径都必须遵守可用观测边界。
