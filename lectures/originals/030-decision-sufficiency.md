# 第030讲｜世界模型的决策充分性：从信息压缩到规划–学习闭环

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

2026 年 11 月 12 日

难度 ★★★★★  预计 20–25 分钟  前置：JEPA、MPC、CEM、MPPI、Actor-Critic、信息瓶颈

上一讲研究了：当机器人检测到异常时，应该继续执行还是进行任务修复？今天进一步追问一个根本问题：

**世界模型究竟需要预测得多准确，才足以帮助机器人做出正确决策？**

这个问题直接关系到 WAM、JEPA、VLA 和 Model-Based RL 的建模目标。一个能够精确重建图像的世界模型，不一定具有更高的任务成功率；一个只输出动作好坏判断的模型，也未必能够支持 CEM、MPPI 这样的迭代规划器。

## 一、研究动机：预测准确与决策正确不是一回事

考虑机械臂要把积木推入指定区域。我们可以要求世界模型预测每一帧的完整视觉图像，也可以只要求它预测积木最终位置，甚至只判断两个候选动作哪个更有可能完成任务。

这些方案保留的信息量不同，但都可能为特定规划问题提供足够的信息。

### 世界模型信息的三个层次

**Mechanism Sufficiency · 机制充分性**

保留足以区分物理动力学机制的信息

**Response Sufficiency · 响应充分性**

保留当前任务下各候选动作的代价信息

**Decision Sufficiency · 决策充分性**

保留足以选择正确或低后悔动作的信息

依据 Wei et al.（2026）的理论层次整理。向下代表对信息区分能力的要求逐渐减弱，不代表实际训练一定更容易。

假设世界的隐藏物理参数为 $\theta$，候选动作序列为 $A$，动作产生的物理后果为 $Y(A;\theta)$。

规划查询 $q$ 指定一个代价函数：

$$
\boxed{J_q(A;\theta)=\ell_q(Y(A;\theta),A)}
$$

其中 $\ell_q$ 可以表示目标距离、接触误差、碰撞惩罚或动作能量。

给定候选集 $C$，规划器的正确目标是：

$$
\boxed{
A_q^*(\theta;C)\in
\arg\min_{A\in C}J_q(A;\theta)
}
$$

关键问题是：世界模型需要保留 $\theta$ 的多少信息，才能选出 $A_q^*$？

如果两个物理世界具有不同摩擦参数，但对当前所有候选动作都给出相同的代价排序，那么当前决策未必需要辨别这种摩擦差异。

反过来，当任务涉及毫米级插入时，微小的动力学变化可能改变最优动作。此时过度压缩会损害控制精度。

## 二、核心数学推导：从世界模型误差得到决策后悔上界

### 2.1 定义 Regret

令世界模型预测的候选代价为：

$$
\widehat J_q(A)
$$

模型选择：

$$
\widehat A=\arg\min_{A\in C}\widehat J_q(A)
$$

我们真正关心的，不是模型代价的均方误差，而是它所选择动作的真实代价比最优动作差多少：

$$
\boxed{
\operatorname{Reg}_q(\widehat A)
=
J_q(\widehat A)-J_q(A^*)
}
$$

这里 Regret 越低，代表决策越接近候选集内最优选择。

### 2.2 推导一个重要定理

假设对候选集中的所有动作，都有统一的预测误差上界：

$$
\sup_{A\in C}
|\widehat J_q(A)-J_q(A)|\leq\epsilon
$$

那么：

$$
\begin{aligned}
J_q(\widehat A)-J_q(A^*)
=&\ [J_q(\widehat A)-\widehat J_q(\widehat A)]\\
&+[\widehat J_q(\widehat A)-\widehat J_q(A^*)]\\
&+[\widehat J_q(A^*)-J_q(A^*)]
\end{aligned}
$$

第二项不大于零，因为 $\widehat A$ 是预测代价最低的候选。

第一项和第三项各不大于 $\epsilon$，因此：

$$
\boxed{
\operatorname{Reg}_q(\widehat A)\leq2\epsilon
}
$$

这就是一个非常有用的结论：**如果模型能够在整个候选集上统一准确地估计代价，就能保证低后悔决策。**

但反过来并不成立。

模型可能对全部动作代价都存在很大的数值偏差，却保持了正确的动作排序，因此仍然选出最优动作。

### 2.3 数值例子

假设两个动作的真实代价为：

$$
J(A)=10.0,\qquad J(B)=10.3
$$

| 模型 | 预测 A | 预测 B | 最终选择 | Regret |
|--------|--------|--------|--------|--------|
| 甲 | 10.1 | 10.4 | A | 0 |
| 乙 | 14.0 | 20.0 | A | 0 |
| 丙 | 10.3 | 10.2 | B | 0.3 |

模型乙的数值预测误差很大，但最终选择正确。模型丙的预测代价更接近真实值，却选错动作。

这说明单纯追求视频像素 MSE、latent RMSE 或动力学重建精度，未必与规划收益一致。

然而，这个例子也不能被误解为“只要会排序就够了”。它只讨论了固定的两个候选动作，尚未涉及规划器如何发现这些候选。

## 三、为什么最终选择只需要一点信息，搜索阶段却需要更多？

第 016–017 讲已经研究过 CEM 和 MPPI。它们与固定候选集不同，因为候选动作是在迭代搜索中逐渐构建出来的。

以 CEM 为例，规划器先从当前采样分布生成候选轨迹，使用世界模型评分，筛选 Elite Set，再更新采样分布。

如果世界模型只能告诉规划器“当前最好的一个动作是谁”，可能足以完成最后一次选择，却无法提供足够信息去调整早期采样分布。

最近论文的实验对此提供了直接证据。

Push-T：世界模型信息用于哪个规划阶段？

| 条件 | 平均动作代价 |
|--------|--------|
| 全程使用完整预测 | 0.179 |
| 仅最终选择使用 1-bit 信息 | 0.180 |
| 搜索阶段使用 1-bit，最终恢复完整预测 | 0.691 |

来源：Wei et al., 2026, Figure 4。数值越低越好。

最重要的观察是：最后才压缩信息，几乎没有损害选择结果；但搜索早期就过度压缩，即使最终重新获得完整预测，规划器也很难挽回已经偏离的候选采样分布。

进一步地，作者在相同名义信息预算下比较不同时间分配：

- 前期使用 4-bit 代价信息、后期使用 1-bit：平均代价 0.189。
- 先使用 1-bit、后期再使用 4-bit：平均代价 0.490。
- 全程使用 2-bit：平均代价 0.275。

这些结果说明，更丰富的预测信息往往在**候选搜索早期**更有价值。

## 四、最新论文案例一：What Must a World Model Distinguish for Planning?

2026 年 9 月 26 日 · arXiv v1 · Georgia Tech / UIUC / 清华大学

**[What Must a World Model Distinguish for Planning?](<https://arxiv.org/html/2609.33030v1>)**

作者：Rongzhe Wei、Hans Hao-Hsun Hsu、Peizhi Niu、Yifan Li、Pan Li。

该论文将“世界模型应该预测什么”从直觉问题转化为信息充分性问题，并在碰撞系统、非线性双摆、Push-T、PushCube 上进行验证。

作者原始 Figure 4、Figure 6、Figure 7 和 Figure 8 均可在 [论文 HTML 的实验图章节](<https://arxiv.org/html/2609.33030v1>) 查看；本讲的数值可视化为按论文数据重绘，并非作者原图。

### 4.1 候选越精细，需要的信息可能越多

对于双摆控制，在 4 秒规划时域、归一化 Regret 门槛 0.02 下，作者测量不同候选动作分辨率对编码信息量的要求：

| 候选动作数量 $K$ | 所需编码率中位数 |
|--------|--------|
| 2 | 0.016 bits/context |
| 8 | 0.080 bits/context |
| 64 | 0.782 bits/context |

这证明当前任务要求的控制分辨率，会改变世界模型所需保留的信息精度。

### 4.2 Query 应该进入世界模型的哪个模块？

作者比较了三种结构。

| 结构 | 动作候选生成 | 物理后果预测 |
|--------|--------|--------|
| ACWM | 不使用 Query | Action-conditioned |
| Joint / WAM-style | Query-conditioned | Query-conditioned |
| Modular | Query-conditioned | Action-conditioned |

依据论文 Figure 7 整理。

Modular 的设计非常值得关注：

$$
\boxed{
A\sim p_\phi(A\mid o,q)
}
$$

先通过目标 $q$ 引导候选生成，再由与查询无关的物理预测器计算：

$$
\boxed{
\widehat Y=F_\psi(o,A)
}
$$

最后使用当前查询重新评价：

$$
\widehat J_q(A)=\ell_q(\widehat Y,A)
$$

这样当任务目标改变时，候选生成可以适应目标，而相同动作的物理预测仍可以被不同目标重复利用。

### 4.3 实验：Query-aware Proposal 是否真的有效？

ManiSkill PushCube · 候选生成方式对成功率的影响



| setting | 任务成功率 |
| --- | --- |
| Query-aware · 8候选 | 30.83% |
| Query-blind · 128候选 | 28.19% |

*512 个新场景、四个目标方向；论文 Figure 6 数据*



Query-aware Proposal 使用 8 个候选动作，获得 30.83% 成功率；Query-blind Proposal 使用 128 个候选，获得 28.19%。

这是 **16 倍更少的候选评估数量**，并不是 16 倍的端到端推理加速。

另一个关键结论是：Joint/WAM-style 模型在已见任务目标上有优势，但这种优势在未见目标组合上明显缩小；模块化方法在未见目标组合下获得更低的 Regret。

不过，三种接口的训练动作分布和模型评估能力并不完全相同，所以不能把所有差异都归因于 Query Conditioning。

---

## 五、最新论文案例二：PL-MPC——世界模型、Critic 与 Actor 如何形成闭环？

2026 年 9 月 30 日 · Rutgers University · arXiv 预印本

**[Beyond Policy Alignment: Closing the Planning–Learning Loop for Robot Control with Learned World Models](<https://arxiv.org/html/2609.39751v1>)**

作者：Kowndinya Boyalakuntla、Yuhan Liu、Abdeslam Boularias。

第一篇论文主要回答世界模型应该保留哪些信息；PL-MPC 进一步回答这些预测信息应当如何与价值学习、候选搜索和 Actor 更新形成反馈闭环。

### 5.1 TD-MPC 的基本优化目标

世界模型预测潜在状态：

$$
z_{h+1}=f_\theta(z_h,a_h)
$$

并预测奖励：

$$
\widehat r_h=R_\theta(z_h,a_h)
$$

MPPI 为候选动作序列打分：

$$
\boxed{
\widehat G(A)=
\sum_{h=0}^{H-1}\gamma^hR_\theta(z_h,a_h)
+\gamma^HV_{\mathrm{term}}(z_H)
}
$$

这里只执行第一个优化动作，然后获取新观测，再重新规划。

问题在于规划与学习不是两个互不相关的模块。

Planner 产生的数据训练 Actor 和 Critic；更新后的 Actor 又改变下一次候选动作的分布；Critic 的预测偏差则影响 Planner 的选择。

因此整个系统是一个不断反馈的闭环。

### 5.2 PL-MPC 的三个改进模块

**MTD**

**Hybrid Multi-step TD Targets**

使用真实 Replay 中可获得的多步奖励，超出 Replay 切片的部分才利用模型预测，使 Critic 更早获得后续奖励信息。

---

**ATE**

**Adaptive Terminal Estimates**

在 MPPI 的终端价值评分中惩罚 Critic Ensemble 分歧，降低规划器过度依赖不确定价值估计的风险。

---

**RAD**

**Return-weighted Actor Distillation**

优先从真实执行回报较高的 Planner 轨迹中蒸馏 Actor，减少低质量规划数据的不利影响。

依据 PL-MPC 原始 Figure 2 整理。

以 ATE 为例，假设 $M$ 个目标 Critic 给出的终端动作价值存在明显分歧：

$$
u_H=
\operatorname{Std}_{i=1,\ldots,M}
Q_{\bar\theta}^{(i)}(z_H,\pi_\theta(z_H))
$$

则可构造：

$$
\boxed{
V_{\mathrm{term}}^{\mathrm{ATE}}
=
Q_\theta^{\mathrm{ra}}(z_H,\pi_\theta(z_H))
-\eta(u_H)u_H
}
$$

它不是从理论上保证 Critic 不会高估，而是在规划中降低对高分歧终端价值的信任。分歧仍然只是一个不确定性代理。

### 5.3 实验结果及重要限制


| task | TD-M(PC)² | PL-MPC |
| --- | --- | --- |
| balance-hard | 98 | 387 |
| hurdle | 199 | 466 |



HumanoidBench Total Average Return。balance-hard：98±18 → 387±255；hurdle：199±13 → 466±200。误差为跨随机种子统计，不是置信区间。

PL-MPC 在困难任务上取得明显的均值提升，但同时存在很大的跨随机种子方差，并且在其他任务中并非全面优于 TD-M(PC)²。作者还发现 RAD 的 Warmup 时机具有明显任务依赖性。

在 KUKA IIWA14 真机扳手–螺母对齐任务上，训练尺寸的成功率从 61.3% 提升到 74.2%，每种方法 31 次试验；其置信区间存在重叠，因此不能仅以点估计断言稳定显著优势。

## 六、科研应用：如何构建真正服务于决策的 WAM？

今天两篇论文提供了一条可以检验的研究路线。

首先，让 VLA/WAM 生成目标条件动作候选：

$$
A^{(i)}\sim p_\phi(A\mid o,l,M)
$$

再用动作条件世界模型预测：

$$
\widehat z_{t+H}^{(i)}
=
F_\psi(z_t,A^{(i)})
$$

然后评价候选动作的任务代价和价值：

$$
S(A^{(i)})
=
-\widehat J(A^{(i)})+
\lambda_Q Q_\omega(z_t,A^{(i)})
$$

最后通过 CEM/MPPI 更新动作分布，执行首个动作或经过安全过滤的动作前缀。

但要证明新架构优于基线，至少应把两种误差分开：

$$
\boxed{
R_{\mathrm{total}}
=
R_{\mathrm{candidate}}
+
R_{\mathrm{selection}}
}
$$

其中第一项是所生成候选集合本身与可达理想动作之间的差距；第二项是模型未能从已有候选中选出最优动作造成的额外损失。这是一种固定比较口径下的 Regret 分解思路，需明确理想候选空间和评估代价。

这能避免一种常见问题：模型最终成功率提高了，却不知道收益来自生成了更好的候选动作，还是对相同候选进行了更准确的排序。

此外，还应将真实控制执行反馈给世界模型。CBF 修改的动作、残差 RL 输出的修正和 VLA 的原始动作可能不同，模型不能始终假设机器人执行了未被修改的名义动作。

## 七、科研实验设计

建议选择 Push-T 或 LIBERO 的一个操作任务，固定数据预算、Action Expert、控制频率与评估状态，再比较以下变量。

| 对照因素 | 实验配置 |
|--------|--------|
| 世界模型目标 | 图像重建 / Latent Dynamics / 候选代价 / 决策排序 |
| Query 的位置 | Proposal / Predictor / 两者 / 都不使用 |
| 搜索信息预算 | 全程高精度 / 前期高后期低 / 前期低后期高 |
| 学习闭环 | TD-MPC 基线 / +MTD / +ATE / +RAD / 完整组合 |
| 执行控制 | 原始动作 / 闭环重规划 / 安全过滤执行 |

需要同时记录预测误差、候选集 Regret、选择 Regret、任务成功率、多步误差、控制延迟、峰值 GPU 显存，以及每次在线训练所消耗的实际交互步数。

尤其要关注**未见任务目标组合**。模型可能只是在已见任务的奖励函数上进行了专门优化，而不是获得了可复用的物理预测能力。

## 八、常见误区

**误区一：预测更准确，规划一定更好。** 不成立。准确性是否有意义取决于它是否保持当前规划查询需要的决策关系。

**误区二：决策充分性意味着模型只需输出一个 bit。** 只对特定、固定候选集合的最后选择阶段可能成立；迭代搜索通常需要更丰富的评价信息。

**误区三：Query-conditioned WAM 一定比 Action-conditioned WM 更好。** 两者具有不同的表达与泛化权衡，必须隔离候选生成、预测和训练分布差异。

**误区四：世界模型误差低代表 Actor-Critic 训练稳定。** Critic 目标偏差、候选搜索分布及 Planner–Actor 失配仍可能放大系统错误。

**误区五：PL-MPC 的实验提升证明了对所有 VLA 都有效。** 论文主要基于 TD-MPC 类连续控制体系，向大规模视觉语言动作模型迁移仍需要新的训练及计算预算验证。

## 九、课后思考题

**数学题：** 假设某世界模型对所有候选动作的预测代价误差上界为 $\epsilon=0.07$。请证明利用该模型选择动作产生的真实 Regret 至多为 0.14，并解释为什么这个结论不能保证动作相对于整个连续动作空间最优。

**科研题：** 如果你拥有一个冻结的 WAM 和 MPPI 规划器，如何设计双因素实验，独立检验“Query-conditioned Proposal”和“Query-conditioned Predictor”的收益？请说明如何固定训练动作覆盖范围，以及如何分别报告候选集合质量和选择质量。

## 十、参考文献

1. [Wei et al., What Must a World Model Distinguish for Planning? (2026-09-26)](<https://arxiv.org/html/2609.33030v1>)
2. [Boyalakuntla et al., Beyond Policy Alignment / PL-MPC (2026-09-30)](<https://arxiv.org/html/2609.39751v1>)
3. [Hansen et al., TD-MPC2: Scalable, Robust World Models for Continuous Control](<https://arxiv.org/abs/2310.16828>)
4. [Schrittwieser et al., Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](<https://arxiv.org/abs/2005.05270>)

---

**一句话总结：** 世界模型并不需要无差别地预测所有物理细节，而应在任务查询、候选动作和搜索阶段所要求的精度上保留足够信息；要让这种信息真正提升机器人控制，还需要让规划器、Critic、Actor 与真实执行形成可靠的学习闭环。
