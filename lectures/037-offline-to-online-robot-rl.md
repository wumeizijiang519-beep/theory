# 第037讲｜真实机器人 Offline-to-Online RL：从分布外价值外推、IQL 到 Replay-Anchored VLA 后训练

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 19 日

难度 ★★★★★  建议学习 25–30 分钟  前置：Bellman 方程、Actor-Critic、Experience Replay、Flow Matching、Action Chunking

上一讲研究了可微接触动力学：怎样利用物理梯度改进机器人动作。今天转向另一个直接影响真机强化学习的根本问题：

**一个 VLA 已经通过示教获得基本操作能力，怎样利用少量真实机器人交互继续提升成功率，同时避免 Critic 高估从未执行过的动作，或者把预训练策略越训练越差？**

这正是 Offline-to-Online Reinforcement Learning 的核心。

在机器人研究中，Offline-to-Online 不只是“先 SFT 再 RL”，还包含三个独立问题：已有数据能否支持可靠的价值估计、在线新数据如何改变策略分布，以及如何将持续收集的数据转化为稳定的策略改进。

今天以两篇近期论文为主案例：


*原对话图组待补。*


**[RAPolicy: Stable and Efficient Real-World Online VLA Post-Training](<https://arxiv.org/abs/2609.22888>)**

2026-09-19 · 复旦大学等

使用 Replay-Anchored Critic、优势加权动作学习和异步采集，解决 VLA 在线后训练的效率及稳定性问题。

---


*原对话图组待补。*


**[BEE: Intervention-Adaptive Real-World Reinforcement Learning with VLA Models](<https://arxiv.org/abs/2609.27450>)**

2026-09-23 · 华南理工大学 / 智元机器人

将人类纠正视为具有不同维度可信度的约束，而不是一组必须完全模仿的动作标签。

---

## 一、理论起源：Offline RL、Replay 与 IQL 是谁发展起来的？

Offline-to-Online RL 并没有一个单独的发明者。它是 Off-Policy Learning、Experience Replay、行为约束优化和机器人在线学习逐步交汇的结果。

### 1.1 重要理论发展节点

1. **1989–1992：Christopher Watkins、Peter Dayan、Long-Ji Lin**
   
   Watkins 在 1989 年博士研究中提出 Q-Learning，Watkins 与 Dayan 在 1992 年给出经典收敛分析。Long-Ji Lin 同年系统研究 Experience Replay、规划和示教对于强化学习的加速作用。
2. **2019：Scott Fujimoto、David Meger、Doina Precup**
   
   在 BCQ（Batch-Constrained Q-Learning）中系统强调，固定数据集中的分布外动作可能引起严重的 Q 值外推误差。限制动作靠近数据分布是重要解决路线。
3. **2020：Ashvin Nair、Abhishek Gupta、Murtaza Dalal、Sergey Levine**
   
   在 AWAC 中结合优势加权策略学习与已有离线数据，研究如何高效地从示教或历史经验过渡到在线强化学习。
4. **2021：Ilya Kostrikov、Ashvin Nair、Sergey Levine**
   
   提出 Implicit Q-Learning（IQL），通过 Expectile Regression 和数据内 Bellman 更新，避免在 Critic 训练中直接评价未见过的动作。
5. **2026：RAPolicy 与 BEE**
   
   将数据支持约束进一步扩展到 Flow-based VLA 的动作块、在线经验回放和人类干预约束，面向真实机器人的持续后训练。

### 1.2 人物关系网：Berkeley 系与国内 VLA 后训练团队

经过公开履历核实的学术关系

![原讲义教学示意图 1](assets/037/diagram-1.svg)

上两组实线代表可证实的博士指导关系；虚线仅表示两组国内研究存在相近的 VLA 在线 RL 技术主题，不代表组织合作或师承。

**Ashvin Nair — Sergey Levine**：Nair 的个人主页与 Berkeley 博士论文资料明确说明，Levine 是其博士导师。两人共同参与 AWAC、IQL 等研究，形成 Berkeley 机器人学习中数据驱动策略优化的重要合作路线。

**Jiarui Yang — Jingjing Chen / Yu-Gang Jiang**：Jiarui Yang 在个人主页明确说明，两位教授共同指导其复旦大学博士研究。他此前在中国科学院信息工程研究所攻读硕士，导师为 Chuan Wang。本讲 RAPolicy 由他与 Jiajin Zhang 共同第一作者，Jingjing Chen 和 Yu-Gang Jiang 共同署名。

**Weihui Zhao — Xiaohan Yan**：BEE 的公开作者信息确认 Weihui Zhao 同时署名华南理工大学和智元机器人，Xiaohan Yan 是智元团队的通讯作者。这里可以确认机构与项目合作，尚不能据此认定双方具有博士师生关系。

从技术思想看，RAPolicy 与 Berkeley IQL/AWAC 路线关系更直接：它明确采用数据内价值学习和优势加权动作回归。BEE 则强调人类干预的可靠性约束，更接近 Interactive RL、Constrained RL 与 Residual RL 的结合。

这属于**方法学谱系**，不能误写为两个团队存在直接师承关系。

---

## 二、核心问题：为什么 Offline RL 会高估从未执行过的动作？

设离线经验数据集为：

$$
\mathcal D=
\{(s_i,a_i,r_i,s_i')\}_{i=1}^{N}
$$

这些样本由行为策略 $\mu(a\mid s)$ 采集。

我们希望训练一个新的策略 $\pi_\theta$，让它比 $\mu$ 获得更高回报。

普通 Q-Learning 的 Bellman 最优更新为：

$$
\boxed{
(\mathcal T^*Q)(s,a)
=
r(s,a)
+
\gamma
\mathbb E_{s'\mid s,a}
\left[
\max_{a'}Q(s',a')
\right]
}
$$

问题出现在：

$$
\max_{a'}Q(s',a')
$$

这一项。

神经网络会给大量从未在数据中出现的动作输出 Q 值，但这些数值可能只是函数逼近器外推的结果。

### 2.1 一个具体的错误外推例子

机器人在某个抓取状态下执行过两个动作：

| 动作 | 数据中是否出现 | 真实 Q 值 | 学习器预测 Q 值 |
|--------|--------|--------|--------|
| 缓慢闭合夹爪 | 是 | 0.8 | 0.78 |
| 小幅调整位置 | 是 | 0.7 | 0.72 |
| 突然大幅旋转手腕 | 否 | 0.1 | 1.50 |

如果直接最大化 Critic 预测值：

$$
\hat a=\arg\max_a\hat Q(s,a)
$$

模型会选择从未执行过的大幅旋转动作。

这是因为：

$$
\hat Q(s,a)=Q(s,a)+\epsilon(s,a)
$$

其中 $\epsilon$ 是估计误差，而最大化操作会倾向于选中存在正向估计误差的动作。

当这些错误预测不断进入 Bellman Target 时，偏差可能继续累积。

### 2.2 分布偏移的数学解释

设历史数据的状态–动作占用分布为：

$$
d_\mu(s,a)
$$

新策略的占用分布为：

$$
d_\pi(s,a)
$$

若数据覆盖假设成立，且存在有限常数：

$$
C=\sup_{s,a:d_\mu(s,a)>0}
\frac{d_\pi(s,a)}{d_\mu(s,a)}
$$

同时 $d_\pi$ 对 $d_\mu$ 绝对连续，则对于非负平方预测误差：

$$
\boxed{
\mathbb E_{d_\pi}[\epsilon^2]
\leq
C\mathbb E_{d_\mu}[\epsilon^2]
}
$$

这一不等式来自分布变换：

$$
\mathbb E_{d_\pi}[\epsilon^2]
=
\mathbb E_{d_\mu}
\left[
\frac{d_\pi}{d_\mu}\epsilon^2
\right]
$$

因此如果 $C$ 很大，训练数据内很小的平均预测误差，也不能保证新策略执行时误差较小。

如果新策略访问了行为策略从未访问过的区域，有限的 $C$ 甚至可能不存在。

这揭示了 Offline RL 的核心矛盾：

**我们希望策略超越示教动作，却又不能过度依赖没有数据支持的动作价值预测。**

2019 年 BCQ 通过行为约束缓解这一问题；2021 年 IQL 则提出一种避免直接评价分布外候选动作的学习方式。

---

## 三、核心理论一：IQL 为什么使用 Expectile Regression？

### 3.1 不在数据外寻找最大 Q，而是在数据内提取较优价值

传统价值改进可能使用：

$$
V(s)\approx\max_aQ(s,a)
$$

IQL 不直接求解这个动作最大值，而是通过已有数据中的动作 Q 值估计一个较高的条件 Expectile。

定义 Expectile Loss：

$$
\boxed{
\mathcal L_V
=
\mathbb E_{(s,a)\sim\mathcal D}
\left[
L_\tau(Q(s,a)-V(s))
\right]
}
$$

其中：

$$
L_\tau(u)=
\begin{cases}
\tau u^2,&u\geq0\\
(1-\tau)u^2,&u<0
\end{cases}
$$

当：

$$
\tau>0.5
$$

时，较高 Q 值对应的正残差受到更大惩罚，优化得到的 $V$ 因而偏向数据中较优动作的价值。

注意，Expectile 不是 Quantile。它仍然使用平方损失，只是对正负残差施加不同的权重。

### 3.2 手算一个 Expectile

假设某一状态下有两个已记录动作：

$$
Q(s,a_1)=2
$$

$$
Q(s,a_2)=8
$$

两个样本同权，令：

$$
\tau=0.7
$$

假设最优 $V$ 位于 2 和 8 之间，目标为：

$$
\mathcal L(V)
=
0.3(V-2)^2+0.7(8-V)^2
$$

求导：

$$
0.6(V-2)-1.4(8-V)=0
$$

得到：

$$
2V=12.4
$$

$$
\boxed{V=6.2}
$$

同一状态下：Mean、Upper Expectile 与 Max

教学计算：$\tau=0.7$ 的上侧 Expectile 偏向高 Q 动作，但并未在连续动作空间中寻找新的最大值。

这也是 IQL 最重要的思想：**利用数据内动作估计较优的状态价值，再通过 Bellman 更新传播收益。**

它不保证完全没有估计误差，也不保证数据中没有优质动作时能够凭空获得最优策略。

---

## 四、核心理论二：从 IQL 到 Advantage-Weighted Regression

### 4.1 IQL 的 Bellman Target

对已记录动作：

$$
a_t^b
$$

构造：

$$
\boxed{
y_t=
r_t+
\gamma(1-d_t)V_{\bar\psi}(s_{t+1})
}
$$

其中 $d_t\in\{0,1\}$ 是终止标记，$V_{\bar\psi}$ 是目标价值网络。

再最小化：

$$
\boxed{
\mathcal L_Q=
\mathbb E_{\mathcal D}
[
(Q_\phi(s_t,a_t^b)-y_t)^2
]
}
$$

这里不需要显式生成下一状态的未见动作：

$$
a_{t+1}\sim\pi_\theta(s_{t+1})
$$

这就是 In-Sample Bellman Backup 的核心优势。

### 4.2 如何让 Actor 模仿较优的历史动作？

定义：

$$
\boxed{
A(s,a)=Q(s,a)-V(s)
}
$$

当某个记录动作：

$$
A(s,a)>0
$$

说明它相对于当前价值基线更好。

我们可以给它更高的行为克隆权重。

从 KL 正则化的策略改进问题：

$$
\max_\pi
\mathbb E_{a\sim\pi}[Q(s,a)]
-\beta D_{\mathrm{KL}}(\pi\|\mu)
$$

可以推导出非参数最优形式：

$$
\boxed{
\pi^*(a\mid s)
\propto
\mu(a\mid s)
\exp\left(\frac{Q(s,a)}{\beta}\right)
}
$$

由于同一个状态下减去 $V(s)$ 只是乘上公共归一化因子，因此等价于使用优势：

$$
\pi^*(a\mid s)
\propto
\mu(a\mid s)
\exp\left(\frac{A(s,a)}{\beta}\right)
$$

于是参数化 Actor 的优势加权模仿目标为：

$$
\boxed{
\mathcal L_{\mathrm{AWR}}
=
-
\mathbb E_{(s,a)\sim\mathcal D}
\left[
w(s,a)\log\pi_\theta(a\mid s)
\right]
}
$$

其中：

$$
w(s,a)=
\exp\left(\frac{A(s,a)}{\beta}\right)
$$

实际训练通常需要 Clip 或归一化权重，避免极少数动作支配优化。

### 4.3 为什么这适合真实机器人？

传统策略梯度需要从当前策略直接收集大量样本。

优势加权回归则允许利用已有示教、在线失败轨迹、成功轨迹和人类修正经验，并倾向于学习其中价值较高的动作。

但需要保留一个重要判断：

**如果历史数据从未包含能完成某个任务关键阶段的动作，优势加权回归本身不能保证发现这种动作。**

因此 Offline-to-Online RL 的在线部分非常重要：它持续扩展状态–动作覆盖范围，让策略拥有新的可学习证据。

---

## 五、最新论文案例一：RAPolicy

2026 年 9 月 19 日 · 预印本 · 复旦大学等

**[Stable and Efficient Real-World Online VLA Post-Training via Asynchronous Replay-Anchored Policy Improvement](<https://arxiv.org/abs/2609.22888>)**

作者：Jiarui Yang、Jiajin Zhang、Bin Zhu、Jingjing Chen、Yu-Gang Jiang。

RAPolicy 的研究问题十分明确：在真实机器人在线后训练中，如何同时解决**采集与优化串行造成的等待**，以及**反复重用历史轨迹造成的价值估计不稳定**。

### 5.1 作者原始 Figure 1：系统的两个瓶颈

## RAPolicy · 作者原始 Figure 1

App source (HTML and JavaScript)

![RAPolicy Figure 1: sequential rollout bottleneck, out-of-support value errors, asynchronous replay-anchored optimization, and real-robot evaluation](<https://flyfaerss.github.io/assets/img/paper2.png>)

作者 Jiarui Yang 个人主页公开的 RAPolicy 原始论文 Teaser / Figure 1。[作者主页与原图出处](<https://flyfaerss.github.io/>)。

左侧说明传统的 Collect–Optimize–Redeploy 模式中，机器人和 Learner 会互相等待。

右侧展示 RAPolicy 的两个 Replay Anchor：Critic 对历史记录动作学习价值，Actor 对同一历史动作及生成潜变量进行优势加权优化。

### 5.2 为什么需要两个不同的 Replay Anchor？

论文认为，只有 Critic 使用经验回放还不够。

假设 Critic 虽然在数据动作上训练，但计算下一状态价值时仍使用：

$$
Q(s_{t+1},\pi_\theta(s_{t+1}))
$$

由于 Actor 在持续更新，这个新动作可能很少出现在 Replay Buffer 中。

于是目标值可能不稳定。

**Critic-side Anchor** 通过独立的 $V(s_{t+1})$ 进行 Bootstrapping。

**Actor-side Anchor** 则让动作生成网络学习记录中的实际动作，而不是依赖不可靠的 Critic Action Gradient 去直接搜索动作空间。

### 5.3 RAPolicy 的动作块 Bellman 方程

论文使用 $\pi_{0.5}$ 的一个动作块：

$$
A_t^b=(a_{t,0}^b,\ldots,a_{t,H-1}^b)
$$

记录样本：

$$
(s_t,A_t^b,R_t,d_t,s_{t+1},z_t)
$$

其中 $R_t$ 是动作块累计折扣奖励，$z_t$ 是生成该动作块时采样的初始高斯噪声。

其 Critic 目标为：

$$
\boxed{
y_t^Q=
R_t+
(1-d_t)\gamma V'(s_{t+1})
}
$$

这里 $\gamma$ 是相邻动作块之间的折扣因子。若从底层步折扣推导，固定长度 $H$ 下通常应对应 $\gamma_{\mathrm{step}}^H$；对于可变动作块长度，需要使用实际执行时域对应的折扣。

论文还采用 Twin Q 网络，以及 $\tau=0.7$ 的 Expectile Regression 训练价值基线。

### 5.4 One-step Flow 与历史噪声配对

这是论文十分值得学习的工程设计。

普通多步 Flow Matching 需要多次积分。RAPolicy 在 Rollout 与在线学习中均使用单步 Flow：

$$
\boxed{
A_t=
F_\theta(s_t,z_t)+\epsilon_t
}
$$

其中：

$$
z_t\sim\mathcal N(0,I)
$$

$$
\epsilon_t\sim\mathcal N(0,\Sigma)
$$

关键不是“所有 Flow 模型都应该只推理一步”，而是论文让部署、数据采集和在线训练使用同一单步动作生成映射。

采集时保存原始 $z_t$。

训练时再次使用同一个 $z_t$：

$$
\hat A_t=F_\theta(s_t,z_t)
$$

而不是重新随机采样。

于是可以计算当前预测和记录动作的残差：

$$
e_t=A_t^b-\hat A_t
$$

在固定高斯探索噪声假设下：

$$
\boxed{
\log p_\theta(A_t^b\mid s_t,z_t)
=
-\frac12e_t^\top\Sigma^{-1}e_t
-\frac12\log\det(2\pi\Sigma)
}
$$

再用：

$$
\boxed{
w_t=
\exp\left(
\operatorname{clip}
\left(
\frac{A_t^{\mathrm{adv}}}{\beta},
-c,c
\right)
\right)
}
$$

加权优化条件似然。

论文设置：

$$
\beta=0.5,\qquad c=3
$$

以上是 RAPolicy 原论文 Eq. (4)–(7) 的核心形式。

为什么保存噪声如此重要？

因为同一场景下不同高斯初始噪声可能对应不同动作模式。重新采样噪声后，原本执行的动作与训练时的生成分支不再一致。

直接保留这个配对，使监督对准真实执行过的动作生成过程。

### 5.5 真实机器人实验

作者在四个单任务设置中，每个任务从仅 10 条示教微调得到的 $\pi_{0.5}$ 出发。

单任务真实机器人成功率



| task | 初始 SFT | EXPO-FT | RAPolicy |
| --- | --- | --- | --- |
| 插充电器 | 5% | 80% | 100% |
| 抓取香蕉 | 15% | 80% | 95% |
| 堆叠积木 | 0% | 30% | 70% |
| 擦白板 | 10% | 10% | 80% |



根据论文 Table I 重绘。每任务、每方法最终评估 20 次；采用相同的单任务在线时间预算。

四任务平均：

$$
SR_{\mathrm{RAPolicy}}=86.25\%
$$

$$
SR_{\mathrm{EXPO-FT}}=50.0\%
$$

这说明在作者测试的少示教在线后训练条件下，RAPolicy 取得了明显收益。

但是必须区分两种比较：

RAPolicy 相对于初始 SFT 的收益，包含了整个在线学习过程；而相对 EXPO-FT 的差异，仍涉及 Actor 优化方式和 Critic 目标等多个模块。

因此，不能直接把所有差异单独归因于 Replay-Anchored Critic。

### 5.6 多任务学习：怎样避免提升弱任务时损害强任务？

作者在共享五任务策略上报告：

初始 SFT

# 52%

26/50

HG-DAgger

# 70%

35/50

RAPolicy

# 88%

44/50

其中原本已经具有 100% 成功率的绿色积木抓放任务，在 RAPolicy 后仍达到 10/10；原本只有 20% 的 Yellow-to-Green 堆叠任务则提高至 90%。

这支持共享策略可以同时维护强任务并改善弱任务，但每任务仅 10 次最终评估，尚不足以充分证明长期持续学习中不存在灾难性遗忘。

### 5.7 消融实验最能说明什么？

在 Plug Charger 任务中，完整单步 Replay-Anchored 方法在约 30 分钟内达到 100% Rollout Success。

如果替换成依靠当前 Actor 预测下一动作的 Critic Target，40 分钟时仅约 10%；即使继续训练至 120 分钟，也仅达到约 40%。

而且后者即使缓存了预测动作，每组更新仍需超过 RAPolicy 三倍的时间。

这里要区分**算法稳定性差异与实际计算成本差异**。当前实验同时改变了价值目标依赖和训练开销，因此不能认为整个性能差距只来自 Bellman Target 精度。

---

## 六、最新论文案例二：BEE——人类纠正不应该被逐维等权模仿

2026 年 9 月 23 日 · 华南理工大学 / 智元机器人

**[BEE: Intervention-Adaptive Real-World Reinforcement Learning with Vision-Language-Action Models](<https://arxiv.org/abs/2609.27450>)**

作者：Weihui Zhao、Xiaohan Yan、Zunian Wan 等。

RAPolicy 主要研究 Replay 数据怎样用于 Critic 与 Actor 更新；BEE 进一步研究：**当数据里包含人类接管动作时，是否应该将所有关节的修正量视为同样可靠？**

### 6.1 作者原始方法图

## BEE · 作者项目原始 Overview

App source (HTML and JavaScript)

![Original BEE framework: frozen VLA proposal, correction model uncertainty, residual policy, replay buffers and human intervention](<https://genie-universal-algorithm.github.io/BEE/assets/overview.png>)

来源：BEE 作者官方 [项目网页](<https://genie-universal-algorithm.github.io/BEE/>)，Method Overview。展示冻结 VLA、Correction Model、Residual Policy 及在线人类干预。

BEE 保留冻结的 VLA：

$$
A_t^{\mathrm{VLA}}
=
\pi_{\mathrm{VLA}}(o_t,l)
$$

再训练残差策略：

$$
\boxed{
A_t^{\mathrm{exec}}
=
A_t^{\mathrm{VLA}}+
\Delta A_t^{\mathrm{RL}}
}
$$

因此它不必完全重建低层操作策略，而是围绕已有 VLA 动作做适当调整。

### 6.2 人类纠正有哪些不确定性？

假设人类发现插头接近插座时存在偏差，于是修正机器人动作。

对于某个动作维度 $i$，定义：

$$
\Delta a_i^H
=
a_i^H-a_i^{\mathrm{VLA}}
$$

其中 $a_i^H$ 是人类纠正动作。

如果同类状态中，不同人类干预样本的修正方向高度一致，说明这一维度的纠正信息可能比较可靠。

如果修正值变化很大，说明该维度可能存在不同可行控制方案、操作习惯差异或噪声。

BEE 使用 Correction Model 预测：

$$
\boxed{
(\mu_i(s),\sigma_i^2(s))
}
$$

分别表示人类修正的条件均值和方差。

### 6.3 为什么使用逐维方差约束？

一个概念化的残差优化目标为：

$$
\boxed{
\begin{aligned}
\min_{\Delta A}\quad&
-Q(s,A^{\mathrm{VLA}}+\Delta A)\\
&+\lambda_0\|\Delta A\|^2\\
&+\lambda_c
\sum_i
\frac{
(\Delta a_i-\mu_i(s))^2
}{
\sigma_i^2(s)+\varepsilon
}
\end{aligned}
}
$$

这是一种简化的研究性表达，用于解释 BEE 的逐维置信度约束；实际论文还包含自适应乘子与具体 RL 更新机制，并非只优化这条固定损失。

其中最重要的关系是：

$$
\boxed{
\text{修正方差越小}
\Rightarrow
\text{偏离人类修正的惩罚越强}
}
$$

但这种关系只有在预测方差能够正确反映条件纠正分布时才有意义。

### 6.4 数值例子

假设两个关节都与预测的人类修正存在：

$$
0.03
$$

的误差。

第一个关节的人类修正标准差为：

$$
\sigma_1=0.01
$$

第二个关节：

$$
\sigma_2=0.10
$$

则忽略稳定项：

$$
\frac{0.03^2}{0.01^2}=9
$$

$$
\frac{0.03^2}{0.10^2}=0.09
$$

两个维度的归一化误差相差：

$$
\boxed{100\times}
$$

这说明，**相同的动作偏差在不同可信度维度上不应总受到同等惩罚。**

### 6.5 论文真实数据验证

作者在 Phone Charging 中分析了七个关节的修正分布，发现不同关节的人类修正波动程度相差约三倍。

## BEE · 作者公开的 Correction Analysis

App source (HTML and JavaScript)

![BEE original human correction analysis showing per-joint correction prediction errors and predicted variance across seven robot joints](<https://genie-universal-algorithm.github.io/BEE/assets/correction-fit.png>)

作者官方项目页 Human Data Analysis。左图比较 VLA 与 Correction Model 对人类修正的预测，右图比较七个关节的修正离散程度。

### 6.6 BEE 实验结果

论文在三个真实机器人任务和一个 LIBERO-Pro 仿真任务上进行主要对照。

BEE · 主论文四项任务平均成功率



| method | 平均成功率 |
| --- | --- |
| 初始 VLA | 38.8% |
| DSRL | 42.1% |
| RLT | 57.5% |
| BEE | 91.2% |



根据作者项目公开的主论文表格重绘。四任务平均，其中 Bowl Placing 为仿真任务；不是四个真机任务的平均。

具体四项任务：

| 任务 | RLT | BEE |
|--------|--------|--------|
| Phone Charging | 58.3% | **100%** |
| Snack Hanging | 21.7% | **85%** |
| Cloth Aligning | 73.3% | **90%** |
| Bowl Placing（仿真） | 76.7% | **90%** |

BEE 报告的平均人类接管比例为 30.5%，RLT 为 49.0%。

这些结果在相同机器人交互预算下具有比较价值。但不同方法使用人类纠正的方式不同，且部分任务初始 SFT 成功率极低，因此不能把 BEE 的全部收益归因于一个逐维方差权重。

### 6.7 消融：是否真的需要考虑纠正可靠性？

Snack Hanging 任务中：

| 方法变体 | 成功率 |
|--------|--------|
| 完整 BEE | **85%** |
| 去除 VLA Proposal 条件 | 15% |
| 直接模仿人类接管动作 | 20% |
| 去掉逐维可信度约束 | 30% |
| 去掉 Correction Model Encoder | 60% |

这一消融说明，VLA Proposal、纠正建模和逐维约束并非冗余设计。尤其直接把人类动作作为拟合目标，在该任务中远不如利用它们约束 Residual RL。

值得注意，BEE 官方项目后来展示了新增的 Plug Insertion 和 Dual-arm Panel Pressing 实验，但它们**没有计入主论文 91.2% 的四任务平均成功率**，不能混在一起报告。

---

## 七、RAPolicy 与 BEE 究竟属于哪两条研究路线？

| 比较维度 | RAPolicy | BEE |
|--------|--------|--------|
| 优化对象 | 单步 Flow VLA Actor | 冻结 VLA 上的 Residual Policy |
| 核心稳定机制 | Replay-Anchored Critic / Actor | 人类纠正的逐维可靠性约束 |
| 利用在线数据 | 成功、失败、人类修正动作块 | RL 轨迹与人类接管 |
| Critic 重点 | 只对数据支持动作进行价值学习 | 引导残差动作的回报优化 |
| 计算特点 | 异步采集与在线更新 | 小型残差策略与纠正模型 |
| 主要风险 | 旧策略数据、价值偏差、噪声配对失准 | 人类纠正偏差、方差校准失准 |

这两篇论文没有在同一个固定任务、固定数据集和统一计算预算下互相比较，所以不能根据 86.3% 与 91.2% 的数值认定 BEE 比 RAPolicy 更强。

其关键区别在于：

**RAPolicy 问的是：如何稳定学习历史数据中真正有价值的动作？**

**BEE 问的是：面对人类纠正，策略应该在哪些动作维度服从，在哪些维度保留自主优化能力？**

这两条思路可能互补，但需要处理两种约束可能冲突的问题。高优势历史动作未必与当前人类纠正一致；人类纠正也未必代表回报最优动作。

---

## 八、与 QGF、WAM 和双臂真机研究的关系

针对已经训练完成的 VLA / WAM，Offline-to-Online RL 可以考虑一种模块化设计。

研究性架构：冻结 VLA 与在线 Replay 改进

**冻结或小规模微调的 VLA / WAM**

当前视觉 + 语言任务 + 本体状态

**Replay Critic**

只对真实记录动作学习价值

**Correction Model**

估计人类纠正与逐维可靠性

**Residual / Action-Chunk Policy Improvement**

优势加权学习 + 有约束的动作调整

**真机执行 → 成功 / 失败 / 人类纠正 → Replay**

本讲提出的研究组合，并非 RAPolicy 或 BEE 已经联合验证的算法。

### 8.1 Q-Guided Flow 的额外挑战

在 QGF 中，动作生成可能直接利用：

$$
\nabla_AQ(s,A)
$$

引导 Flow。

但如果当前候选动作：

$$
A\notin\operatorname{supp}(\mathcal D)
$$

则 Critic 对它的价值与梯度可能不可靠。

这说明 QGF 不仅需要高质量的 Q 函数，还需要关注**引导过程中动作是否离开价值函数有数据支持的区域**。

可以考虑加入动作分布信任约束：

$$
\boxed{
\max_A Q(s,A)
\quad
\mathrm{s.t.}\quad
d(A,\mathcal D_s)\leq\epsilon
}
$$

其中 $d(A,\mathcal D_s)$ 衡量动作与相似状态下历史动作分布的距离。

这是一种研究性约束形式。实际使用时还必须定义高维动作块的距离、条件状态邻域以及计算开销。

### 8.2 WAM 能否降低在线真实机器人交互成本？

世界模型可以提供模拟轨迹：

$$
\hat\tau=
(s_0,A_0,\hat s_1,\ldots)
$$

用来补充真实数据。

但如果 WAM 对接触和长时序动力学预测不准确，模拟动作可能偏离真实数据分布，进一步加剧价值外推。

因此世界模型数据不应无条件混入真实 Replay，而应至少记录其来源，并通过独立真实执行验证其动作排序价值。

一种实验方式是分别训练：

$$
Q_{\mathrm{real}}
$$

和：

$$
Q_{\mathrm{real+imagined}}
$$

在同一批真实测试动作上比较预测误差，判断模拟数据是否真正改善了数据覆盖，而不是制造错误的高 Q 动作。

### 8.3 人类纠正应该怎样进入双臂训练？

对于双臂七自由度关节或末端动作，可能有不同的修正可靠性。

例如插接过程中，人类总是稳定地修正向下位移，却在腕部旋转上表现出多种有效策略。

如果直接对所有维度做均方误差模仿，可能过度压制某些本来正确的旋转策略。

BEE 提示可以保留：

$$
\Sigma_{\mathrm{correction}}(s)
$$

对不同维度施加不同约束。

进一步研究可以从对角协方差扩展到完整协方差，以表示关节之间的相关修正，例如左臂微调时右臂需要协同保持物体姿态。

但完整协方差会提高估计难度，尤其在纠正样本较少时可能出现病态协方差和不可靠的逆矩阵。

---

## 九、科研实验设计：怎样做一套有说服力的 Offline-to-Online VLA 实验？

建议在相同的 $\pi_{0.5}$ checkpoint 与真实机器人平台上，固定动作表示、控制频率、初始示教数量及在线数据预算。

| 实验组 | 方法 | 检验问题 |
|--------|--------|--------|
| A | 只做 SFT | 原始示教能力 |
| B | SFT + 在线 DAgger | 人类纠正模仿的收益 |
| C | SFT + IQL/AWR | 数据内优势加权改进 |
| D | C + Stored-Latent Flow 更新 | 动作生成分支配对的收益 |
| E | 冻结 VLA + Residual RL | 残差策略的独立收益 |
| F | E + 逐维纠正可信度约束 | 人类修正约束的独立收益 |

要特别避免两种常见的预算不公平。

第一，某方法在 60 分钟内完成了更多梯度更新，另一方法则因计算成本高只完成较少更新。这既涉及学习算法，也涉及系统吞吐，应分别报告等墙时与等更新次数比较。

第二，某方法使用了更多人类接管轨迹。即使机器人在线执行时间相同，人类纠正也是一种额外监督资源，因此必须分别统计干预时间与干预数据数量。

### 三个优先开展的消融

**分布外动作压力测试：** 在已记录动作周围加入不同幅度的扰动，检测 Critic 的预测排序是否随偏移幅度失真。比较 Q 最大化、数据内 AWR 和带信任约束的 QGF。

**Replay 版本偏移测试：** 将旧策略、当前策略与人类纠正轨迹分开存储，并逐渐调整混合比例。检查成功率、价值误差以及旧策略数据是否造成梯度冲突。

**人类纠正噪声实验：** 固定相同的人类纠正动作，分别用等权 MSE、逐维方差惩罚和完整协方差惩罚训练残差策略。重点比较动作维度相关性、成功率与接管比例。

最终建议同时报告任务成功率、单位真实交互时间成功率增量、Critic Bellman Error、动作分布偏移、GPU 训练时间、干预频率、训练任务遗忘程度和未见初始状态成功率。

对于真机，应在独立的最终测试 episode 上进行评估，避免使用训练过程中的 Rollout Success 直接代替最终部署性能。

---

## 十、常见误区与理论边界

**误区一：IQL 绝不会产生分布外错误。** 它避免在 Critic 更新中直接查询未见动作，但神经网络仍有状态泛化误差，策略在部署中仍可能进入未覆盖区域。

**误区二：Replay Buffer 越大越好。** 旧数据包含不同策略版本、不同任务和不同环境条件，未经控制的混合可能导致价值与行为监督冲突。

**误区三：优势加权模仿等于真实 Policy Gradient。** 它使用数据行为回归近似策略改进，具体目标与原始在线策略梯度并不完全相同。

**误区四：冻结 VLA 就不会破坏原有能力。** 即使主干不变，Residual Policy 仍可能输出不良修正，造成原本成功任务失败。

**误区五：人类纠正始终是最优动作。** 不同操作者可以采取不同的有效控制策略；人类纠正既可能包含经验，也可能包含噪声和操作偏好。

**误区六：在线后训练成功率提高说明 Critic 已经准确。** Actor 结构、示教复用、数据采集策略和干预机制都可能带来增益，必须通过独立价值诊断和消融隔离。

---

## 十一、课后思考题

**题目 1：Expectile 与优势权重计算**

假设同一状态有两个数据内动作：

$$
Q(s,a_1)=2,\qquad Q(s,a_2)=8
$$

且：

$$
\tau=0.7
$$

先求其 Expectile $V(s)$，再分别计算：

$$
A_i=Q(s,a_i)-V(s)
$$

然后令：

$$
\beta=0.5,\qquad c=3
$$

计算：

$$
w_i=
\exp(\operatorname{clip}(A_i/\beta,-c,c))
$$

并解释为什么必须限制权重，否则训练可能被极少数高优势样本主导。

**题目 2：Bellman Target 与动作块时间尺度**

假设某个动作块的累计折扣奖励为：

$$
R_t=0.2
$$

下一状态价值为：

$$
V'(s_{t+1})=0.6
$$

动作块之间的折扣因子：

$$
\gamma=0.95
$$

且任务未终止。

请计算：

$$
y_t^Q
$$

进一步讨论，若不同动作块分别执行 5 步和 15 步，为什么不能始终机械地使用同一个底层时间步折扣？

**题目 3：科研方案**

在一个冻结的双臂 $\pi_{0.5}$ 策略上，同时拥有真实机器人 Replay、少量人类接管数据和一个 JEPA 世界模型。

请设计一套 Offline-to-Online 策略改进实验，比较 Replay-Anchored AWR、Q-Guided Flow、Residual RL 和逐维纠正可信度约束，并提出一种诊断方式，区分策略提升来自更好的数据覆盖、Critic 改进还是人类监督。

---

## 十二、参考文献与人物资料

1. Watkins &amp; Dayan. *Technical Note: Q-Learning*\. Machine Learning, 1992. [经典 Q-Learning 论文](<https://mlanthology.org/mlj/1992/watkins1992mlj-technical/>)
2. Lin. *Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and Teaching*\. Machine Learning, 1992. [Experience Replay 早期研究](<https://mlanthology.org/mlj/1992/lin1992mlj-selfimproving/>)
3. Fujimoto, Meger &amp; Precup. *Off-Policy Deep Reinforcement Learning without Exploration*\. ICML, 2019. [BCQ 原论文](<https://proceedings.mlr.press/v97/fujimoto19a.html>)
4. Nair et al. *AWAC: Accelerating Online Reinforcement Learning with Offline Datasets*\. 2020. [AWAC](<https://arxiv.org/abs/2006.09359>)
5. Kostrikov, Nair &amp; Levine. *Offline Reinforcement Learning with Implicit Q-Learning*\. 2021. [IQL 原论文](<https://arxiv.org/abs/2110.06169>)
6. Yang et al. *Stable and Efficient Real-World Online VLA Post-Training via Asynchronous Replay-Anchored Policy Improvement*\. 2026-09-19. [RAPolicy 论文](<https://arxiv.org/abs/2609.22888>)
7. Zhao et al. *BEE: Intervention-Adaptive Real-World Reinforcement Learning with Vision-Language-Action Models*\. 2026-09-23. [BEE 论文](<https://arxiv.org/abs/2609.27450>)
8. [Ashvin Nair 个人主页与导师信息](<https://ashvin.me/>) · [Jiarui Yang 个人主页与复旦博士指导关系](<https://flyfaerss.github.io/>)。

---

**一句话总结：** Offline-to-Online VLA 后训练的核心不是简单增加真实交互次数，而是让价值学习依赖有数据支持的动作、让 Actor 有选择地学习高价值经验，并利用人类纠正的可靠部分约束危险探索；从 Berkeley 的 AWAC/IQL 到复旦 RAPolicy 和智元 BEE，技术演进正从纯算法式策略改进走向数据、监督与真实机器人系统的联合设计。
