# 第045讲｜Successor Features 与零样本强化学习：如何让机器人学一次技能，却能够完成不同的新任务？

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 27 日

难度 ★★★★★  建议学习 25–30 分钟  前置：Bellman 方程、Q-Learning、世界模型、Offline RL、VLA

前几讲主要研究机器人运动控制、双臂协作以及预测风险。今天重新回到强化学习，讨论一个关系到通用具身智能能否真正实现的核心问题：

**为什么机器人每遇到一个新任务，就要重新设计奖励函数、训练 Critic，甚至重新训练整个 Policy？**

例如，一台机器人已经学会搬运杯子。现在我们提出几个新要求：

- 尽可能快速地搬运杯子；
- 尽可能平稳地搬运装满水的杯子；
- 搬运易碎杯子时减少碰撞和接触力；
- 在完成搬运的同时尽可能降低能耗。

这些任务具有相似的物理过程，却有不同的优化目标。

Successor Features（SF，后继特征）的核心思想，就是将机器人对未来行为结果的预测，与人类对这些结果的价值判断分离。

这样，任务奖励发生变化时，机器人就有机会直接复用已有知识，而不必从头学习。

本讲重点分析两项近期研究：

**[InterEvolve: Test-Time Evolution of Reward Programs for Humanoid Loco-Manipulation](<https://arxiv.org/abs/2610.02196>)**

2026-10-01 首发 · 伊利诺伊大学香槟分校

将 Forward-Backward 行为基础模型与 LLM 奖励程序搜索结合，在冻结人形机器人控制器的情况下发现新的操作策略。已开展 Unitree G1 真机实验。

---

**[Robust Successor Features](<https://arxiv.org/abs/2609.31016>)**

2026-09-25 首发，11-04 更新 · EWRL 2026

将传统 Successor Features 从奖励函数迁移进一步扩展到环境动力学变化，为理解 Sim-to-Real 中的跨环境知识复用提供理论依据。

---

## 一、理论起源、学术派系与人物关系网

### 1.1 从预测未来状态，到预测未来行为价值

### 1993

**Peter Dayan — Successor Representation**

在 Neural Computation 发表奠基论文，提出利用未来状态的折扣访问情况进行状态表征，而不是只依据当前状态外观判断其相似性。

---

### 2017

**André Barreto、David Silver 等 — Successor Features + GPI**

DeepMind 团队将后继表征扩展至连续特征空间，并结合 Generalized Policy Improvement，建立跨奖励任务迁移的性能保证，同时开展仿真机械臂实验。

---

### 2021

**Ahmed Touati、Yann Ollivier — Forward-Backward Representation**

利用无奖励交互数据学习能够服务多种未来奖励目标的预测表征，进一步推动 Zero-Shot RL。

---

### 2026

**InterEvolve / Robust Successor Features**

分别研究通用机器人行为模型的测试时任务适应，以及奖励与动力学同时变化时的价值知识迁移。

### 1.2 重点学术关系：DeepMind 强化学习体系与 UIUC 具身研究体系

![原讲义教学示意图 1](assets/045/diagram-1.svg)

蓝绿实线表示已核实的博士指导或论文合作关系；中间虚线仅表示方法学上的技术继承，不代表两组研究人员具有直接师承关系。

**Richard Sutton 与 David Silver：** 阿尔伯塔大学官方资料明确确认 Silver 是 Sutton 的博士生。2017 年，Sutton 参与建立 DeepMind Alberta；Silver 与 Barreto 在同一时期共同推进强化学习中的后继特征与策略迁移研究。

**André Barreto 与 David Silver：** 两人不只共同发表了 2017 年 NeurIPS 的 SF 奠基研究，还共同参与后续的深度强化学习迁移与 Option Keyboard 研究。Barreto 的公开学术主页将这些工作归纳为一条连续的研究路线。

**Yu-Xiong Wang 与 Liang-Yan Gui：** 两位研究者均具有 CMU 的学术经历。Wang 在 CMU Robotics Institute 由 Martial Hebert 指导；Gui 在 CMU 由 José M. F. Moura 指导。他们目前共同指导 UIUC 的机器人与物理交互研究，InterEvolve 共同第一作者 Sirui Xu 的个人主页明确确认了这一双导师关系。

### 1.3 不同学术路线究竟在争论什么？

| 研究路线 | 核心思想 | 主要代价 |
|--------|--------|--------|
| Model-Free RL | 直接学习特定任务的价值或策略 | 任务改变后通常需要适应 |
| Model-Based RL | 学习环境动力学，再针对任务规划 | 多步预测与搜索成本 |
| Successor Features | 学习未来特征的累计占用情况 | 依赖特征表达与已有策略 |
| Forward-Backward | 学习可服务多种奖励的行为表征 | 需要广泛的交互数据与预训练 |

SF 和 FB 的研究路线介于传统 Model-Free RL 与显式世界模型之间：它们保留对未来行为结果的预测能力，但不一定需要逐帧重建未来世界。

这对于当前 WAM 研究具有很大的参考价值。

---

## 二、实际工程问题：为什么传统 Critic 很难直接迁移？

假设一个机器人执行搬运任务，我们定义三种可测量的行为结果。

| 行为结果 | 数据来源 |
|--------|--------|
| 搬运成功 | 物体位姿与目标区域检测 |
| 运动能耗 | 电机功率积分或经过验证的代理指标 |
| 接触冲击 | 力传感器或接触状态估计 |

传统 RL 可以将它们组合为：

$$
\boxed{
r_t=10c_t-0.5e_t-2f_t
}
$$

其中 $c_t$ 表示完成事件，$e_t$ 和 $f_t$ 分别是归一化的能耗与冲击指标。

Critic 学习：

$$
Q^\pi(s,a)=
\mathbb E_\pi
\left[
\sum_{k=0}^{\infty}
\gamma^kr_{t+k}
\right]
$$

这里存在一个信息压缩问题：当三个不同的物理指标被组合成一个标量奖励后，Critic 通常只保存组合后的长期价值。

如果现在把任务改成搬运易碎物体，将冲击惩罚权重从 2 提高至 10：

$$
r'_t=10c_t-0.5e_t-10f_t
$$

原来的 Q 函数就不一定能够评价新任务。

因为它没有明确告诉我们，原来的价值中有多少来自成功、多少来自低能耗，又有多少来自低冲击。

**Successor Features 的解决方法是：先保留这些行为结果的长期预测，再根据不同任务进行加权。**

传统 Critic 与 Successor Features 的信息流区别

教学自绘。后继特征保留长期行为结果的不同分量，从而使任务偏好与预测知识能够相对独立地变化。

## 三、核心理论一：Successor Representation 究竟是什么？

在理解后继特征之前，先理解 Peter Dayan 的 Successor Representation（SR）。

假设一个简单机器人工作区包含四种状态：

$$
\mathcal S=
\{s_1,s_2,s_3,s_4\}
$$

分别代表接近物体、抓取物体、搬运物体和到达目标。

定义：

$$
\boxed{
M^\pi(s,s')
=
\mathbb E_\pi
\left[
\sum_{k=0}^{\infty}
\gamma^k
\mathbf1(s_{t+k}=s')
\mid s_t=s
\right]
}
$$

这个量表示：机器人当前处于 $s$，随后遵循策略 $\pi$，未来会以多大的折扣累计程度访问状态 $s'$。

注意，它不是单步状态转移概率，也不一定小于 1。一个状态如果被反复访问，其累计折扣访问量可能大于 1。

### 3.1 工程数值算例

假设机器人严格按照以下顺序执行：

假设每个状态访问一次，并在完成状态之后结束任务。

从第一个状态出发，后继表征可以写成：

$$
M^\pi(s_1,\cdot)
=
[1,\ 0.9,\ 0.81,\ 0.729]
$$

如果任务奖励为：

$$
r=[0,0,0,10]^\top
$$

那么当前状态价值：

$$
V^\pi(s_1)
=
M^\pi(s_1,\cdot)r
=
0.729\times10
$$

$$
\boxed{V^\pi(s_1)=7.29}
$$

如果任务完成奖励提高到 20：

$$
V^\pi_{\mathrm{new}}(s_1)
=
0.729\times20
=
14.58
$$

不需要重新计算整条状态访问路径。

这就是 SR 最重要的知识复用机制。

### 3.2 为什么后继表征与世界模型有关？

假设 $P^\pi$ 是给定策略下的状态转移矩阵，并将终止状态之后的访问停止计入模型。

那么：

$$
M^\pi
=
I+\gamma P^\pi+
\gamma^2(P^\pi)^2+\cdots
$$

当 $\gamma<1$ 时：

$$
\boxed{
M^\pi=(I-\gamma P^\pi)^{-1}
}
$$

这个公式可以通过几何级数得到。

普通动力学模型 $P^\pi$ 主要描述下一步可能去哪里；后继表征 $M^\pi$ 则进一步汇总未来多个时间步的访问情况。

因此可以将 SR 理解为一种**依赖策略的长期预测模型**。

但真实机器人状态空间包含图像、连续关节角、速度和接触信息，不可能枚举所有状态并直接构造一个巨大的矩阵。

这就需要 Successor Features。

---

## 四、核心理论二：Successor Features 的数学推导

### 4.1 将奖励分解为物理特征与任务权重

假设一次机器人状态转移：

$$
(s_t,a_t,s_{t+1})
$$

可以提取一个 $d$ 维特征向量：

$$
\phi(s_t,a_t,s_{t+1})
\in\mathbb R^d
$$

奖励可以表示为：

$$
\boxed{
r_w(s,a,s')=\phi(s,a,s')^\top w
}
$$

其中 $w$ 是任务权重。

对于搬运任务，可以构造：

$$
\phi_t=
\begin{bmatrix}
c_t\\
-e_t\\
-f_t
\end{bmatrix}
$$

负号表示希望减少能耗和冲击。

例如：

$$
w=
\begin{bmatrix}
10\\0.5\\2
\end{bmatrix}
$$

需要注意，真实传感器中的能量、力和完成事件具有不同单位，工程中应先归一化，或者为权重赋予相应量纲。

### 4.2 从普通 Q 函数推导 SF

从 Q 函数定义开始：

$$
Q_w^\pi(s,a)
=
\mathbb E_\pi
\left[
\sum_{k=0}^{\infty}
\gamma^kr_{w,t+k}
\right]
$$

将线性奖励形式代入：

$$
=
\mathbb E_\pi
\left[
\sum_{k=0}^{\infty}
\gamma^k\phi_{t+k}^\top w
\right]
$$

由于任务权重 $w$ 固定，可以移到期望之外：

$$
=
\left(
\mathbb E_\pi
\left[
\sum_{k=0}^{\infty}
\gamma^k\phi_{t+k}
\right]
\right)^\top w
$$

定义 Successor Features：

$$
\boxed{
\psi^\pi(s,a)
=
\mathbb E_\pi
\left[
\sum_{k=0}^{\infty}
\gamma^k\phi_{t+k}
\mid s_t=s,a_t=a
\right]
}
$$

最终得到本讲最重要的公式：

$$
\boxed{
Q_w^\pi(s,a)=\psi^\pi(s,a)^\top w
}
$$

### 4.3 它到底改变了什么？

普通 Critic 的输出可能是：

```python
q.shape == (batch_size, 1)
```

Successor Feature 网络则输出：

```python
psi.shape == (batch_size, feature_dim)
```

假设特征维度是 32，那么网络不再只预测一个 Q 值，而是预测 32 个未来累计特征。

对于每个新任务，只需要提供新的权重：

```python
q = (psi * task_weights).sum(dim=-1)
```

这一步可以在 GPU 上通过非常简单的张量运算完成。

**真正昂贵的未来行为预测已经由预训练的 SF 网络完成，任务切换时不需要重新预测整条轨迹才能得到价值。**

不过，这里仍然是对既定后续策略的价值评价，不代表仅通过修改权重就自动得到了新任务的最优策略。

---

## 五、完整算例：同一个机器人为什么会在不同任务中选择不同动作？

假设机器人存在三种候选行为。

SF 网络预测得到以下折扣累计特征：

| 候选行为 | 完成特征 | 累计能耗 | 累计接触冲击 |
|--------|--------|--------|--------|
| 快速搬运 | 0.90 | 3.0 | 2.0 |
| 平稳搬运 | 0.80 | 1.4 | 0.3 |
| 极低速搬运 | 0.60 | 0.9 | 0.1 |

本讲构造的教学数据。各列是归一化后的长期累计特征，不是瞬时测量值，也不是某篇论文的实验结果。

### 5.1 普通搬运任务

奖励权重：

$$
w=[10,\ 0.2,\ 0.2]
$$

快速搬运：

$$
Q_{\mathrm{fast}}
=9-0.6-0.4=8.0
$$

平稳搬运：

$$
Q_{\mathrm{smooth}}
=8-0.28-0.06=7.66
$$

快速搬运得分更高。

### 5.2 易碎物体搬运

将冲击惩罚提高：

$$
w'=[10,\ 0.2,\ 3]
$$

此时：

$$
Q'_{\mathrm{fast}}
=9-0.6-6=2.4
$$

$$
Q'_{\mathrm{smooth}}
=8-0.28-0.9=6.82
$$

机器人就应该在这两个候选行为中优先选择平稳搬运。

### 交互实验：不训练网络，只改变任务奖励

任务完成权重

> **Slider**
>
> Current value unavailable.
>
> **Range:** 2 to 20
>
> **Step:** 0.5

能耗惩罚权重

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0 to 3
>
> **Step:** 0.1

接触冲击惩罚权重

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0 to 10
>
> **Step:** 0.1

---

当前候选最优行为

三个行为的未来特征预测始终不变。只有任务权重发生变化，候选行为的价值与排序便随之变化。

这正是 Reward Transfer（奖励迁移）最直观的工程意义。

---

## 六、核心理论三：如何用强化学习训练 Successor Features？

SF 也满足 Bellman 递推关系。

从未来特征的定义出发：

$$
\psi^\pi(s_t,a_t)
=
\mathbb E_\pi
\left[
\phi_t+
\gamma\phi_{t+1}+
\gamma^2\phi_{t+2}+\cdots
\right]
$$

将第一个特征与后续特征分离：

$$
\boxed{
\psi^\pi(s_t,a_t)
=
\mathbb E
\left[
\phi_t+
\gamma\psi^\pi(s_{t+1},a_{t+1})
\right]
}
$$

其中：

$$
a_{t+1}\sim\pi(\cdot\mid s_{t+1})
$$

这与普通 Bellman 方程非常相似。

| 普通 TD Learning | Successor Feature TD |
|--------|--------|
| 即时标量奖励 $r_t$ | 即时特征向量 $\phi_t$ |
| 未来标量价值 $Q$ | 未来累计特征 $\psi$ |
| 标量预测误差 | 向量预测误差 |
| 主要服务当前奖励 | 可以服务多种奖励权重 |

### 6.1 一次真实训练更新怎样发生？

假设机器人某一步测得：

$$
\phi_t=[0,-0.2,-0.1]
$$

意味着这一时刻尚未完成任务，但消耗了一部分能量并产生了一定冲击。

目标网络预测：

$$
\psi_{\mathrm{next}}=[0.8,-1.0,-0.2]
$$

折扣因子：

$$
\gamma=0.9
$$

则 Bellman Target 为：

$$
y^\psi=
\phi_t+\gamma\psi_{\mathrm{next}}
$$

$$
\boxed{
y^\psi=[0.72,-1.1,-0.28]
}
$$

训练网络预测这个向量，而不是单独预测某一个奖励对应的 Q 值。

### 6.2 PyTorch 教学实现

```python
import torch
import torch.nn.functional as F

# obs:      [B, obs_dim]
# actions:  [B, action_dim]
# features: [B, feature_dim]
# done:     [B, 1]

with torch.no_grad():
    next_actions = policy(next_obs)

    next_psi = target_sf(
        next_obs, next_actions
    )

    target = (
        features
        + gamma * (1.0 - done) * next_psi
    )

pred_psi = sf_network(obs, actions)

loss = F.mse_loss(pred_psi, target)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

这段代码展示的是给定策略的 SF 价值评价过程，并不是一个完整的离线强化学习算法。

如果使用离线机器人数据，还需要处理上一阶段课程讲过的 OOD Action、数据覆盖不足和 Bootstrapping 偏差等问题。

SF 不会自动消除普通 Offline RL 的训练困难。

---

## 七、核心理论四：Generalized Policy Improvement（GPI）

现在我们已经能够针对新任务重新评价旧策略。

但仍然存在一个问题：

**怎样从多个已训练策略中提取出最适合新任务的行为？**

假设已有三种机器人策略：

$$
\Pi=\{\pi_1,\pi_2,\pi_3\}
$$

分别擅长快速操作、平稳操作和节能操作。

对于新任务权重 $w$，可以计算：

$$
Q_w^{\pi_i}(s,a)
=
\psi^{\pi_i}(s,a)^\top w
$$

GPI 进一步定义新策略：

$$
\boxed{
\pi_{\mathrm{GPI}}(s)
\in
\arg\max_a
\max_iQ_w^{\pi_i}(s,a)
}
$$

这意味着机器人不必在整个 Episode 中固定使用某个旧策略，而可以在每个决策时刻从已有策略的价值知识中选择更好的动作。

### 7.1 数值算例

假设当前机器人处于接近杯子的状态，候选动作只有三种：

| 后续策略 | 直接抓取 | 调整姿态 | 减速接近 |
|--------|--------|--------|--------|
| 快速策略 | 8.1 | 5.0 | 6.2 |
| 平稳策略 | 6.4 | 9.0 | 8.7 |
| 节能策略 | 7.0 | 6.2 | 8.2 |
| 各动作最大价值 | 8.1 | **9.0** | 8.7 |

GPI 选择调整姿态。

下一次决策时，它可能根据新的状态，选择另一个旧策略所支持的动作。

GPI 动作选择矩阵

教学构造的 Q 值。每个元素表示先执行对应动作，再遵循对应后续策略时，在当前新任务下的期望价值。

### 7.2 GPI 有什么理论保证？

在精确价值函数以及相同 MDP 的条件下：

$$
Q_w^{\pi_{\mathrm{GPI}}}(s,a)
\geq
\max_iQ_w^{\pi_i}(s,a)
$$

也就是说，GPI 构造出的策略至少不会比策略库中最好的单个策略差。

如果使用近似价值函数，且满足统一误差界：

$$
|\hat Q_i(s,a)-Q_i(s,a)|
\leq\epsilon
$$

则经典 GPI 性能下界可以写为：

$$
\boxed{
Q^{\pi_{\mathrm{GPI}}}(s,a)
\geq
\max_iQ_i(s,a)
-
\frac{2\epsilon}{1-\gamma}
}
$$

这是 Barreto 等人 2017 年研究的重要贡献。

它还有一个非常实际的警告：长时序任务对价值估计误差十分敏感。

假设：

$$
\epsilon=0.02,\qquad\gamma=0.99
$$

则误差项：

$$
\frac{2\times0.02}{1-0.99}=4
$$

理论下界可能变得相当宽松。

因此，不能仅因为 SF 具有理论性能保证，就直接认为一个未经充分验证的深度网络能可靠地实现零样本最优控制。

对于连续高维 VLA 动作空间，如果只对有限个候选 Action Chunk 进行搜索，而不是求出真正的全动作空间最大值，经典保证也需要额外考虑搜索误差。

---

## 八、核心理论五：Forward-Backward Representation

传统 SF 有一个限制：我们通常需要先指定一组行为特征 $\phi$。

例如定义能耗、抓取成功、速度和接触力，但未来的人类任务可能需要其他未被提前考虑的属性。

Ahmed Touati 和 Yann Ollivier 在 NeurIPS 2021 提出了 Forward-Backward Representation，进一步探索如何学习能够服务多种未知未来奖励的通用行为表示。

### 8.1 核心直觉

假设机器人拥有一个大型 Replay Buffer，其中记录了大量不同物理行为产生的状态。

Forward 网络学习：

**当前采取某个动作，在指定行为策略下，未来能够到达哪些状态？**

Backward 网络学习：

**每个潜在目标状态，应当被映射到怎样的任务表征？**

对于状态奖励 $r(s)$，一种典型的奖励嵌入形式为：

$$
\boxed{
z_r=
\mathbb E_{s\sim\rho}
[r(s)B_\theta(s)]
}
$$

其中：

- $\rho$：用于奖励推断的参考状态分布；
- $B_\theta(s)$：Backward Representation；
- $r(s)$：新任务对该状态的奖励；
- $z_r$：与新任务对应的潜变量。

随后使用一个任务条件策略：

$$
\boxed{
a_t=\pi_\theta(s_t,z_r)
}
$$

FB 行为基础模型的训练与部署

![原讲义教学示意图 2](assets/045/diagram-2.svg)

根据 FB 理论绘制的教学结构图。实际 FB 训练还包括后继测度的分解、相应 TD 损失和表示约束，不能简单等价于两个普通 Encoder。

这里已经出现了一个与 VLA 十分相似的架构思想。

VLA 使用语言或视觉作为行为条件，而 FB 则尝试使用奖励函数导出的 Latent Prompt 作为行为条件。

两者的区别在于，FB 的任务表征直接与长期回报优化建立联系。

---

## 九、最新论文案例一：InterEvolve

2026 年 10 月 1 日 · UIUC · Zhuo Lin、Sirui Xu 等

**[InterEvolve: Test-Time Evolution of Reward Programs for Humanoid Loco-Manipulation](<https://arxiv.org/abs/2610.02196>)**

[作者官方项目主页与真实 G1 实验视频](<https://sirui-xu.github.io/InterEvolve/>)

这篇论文的重要价值是：它不仅尝试让机器人复用已有技能，还探索如何在测试时修改任务奖励，使机器人发现人类一开始没有想到的操作策略。

### 9.1 为什么有通用控制器，机器人仍然不会完成新任务？

假设人形机器人已经学会推箱子、搬箱子、抬箱子。

现在要求：

**只用脚将箱子移动到指定位置，不允许用手。**

控制器可能拥有相关的运动能力，但怎样组织这些能力，仍然是未知问题。

InterEvolve 认为，可以让控制器保持冻结，由外层系统不断修改奖励程序，尝试激发不同的已有行为。

### 9.2 论文的方法架构

InterEvolve 的三层系统

**LLM Agent · 奖励程序设计**

任务语言、场景、历史技能库、失败反馈

**结构搜索**

奖励项、任务阶段、切换条件

**CMA-ES**

优化奖励权重、阈值等参数

**Object-Aware FB Controller**

奖励程序 → Latent Prompt → 冻结控制器

**并行仿真 Rollout + 固定 Verifier**

判断任务是否成功，返回失败原因并指导下一轮修改

迭代奖励程序，保留经过验证的技能

依据作者 Figure 2 绘制的教学结构图，并非作者原图。本次原始 PDF 图像提取未成功，可直接阅读 [原论文 Figure 2](<https://arxiv.org/abs/2610.02196>) 或 [作者项目中的 Method 与 Deploy 演示](<https://sirui-xu.github.io/InterEvolve/>)。

### 9.3 奖励程序和普通奖励函数有什么不同？

普通奖励函数可能在整个 Episode 中保持不变。

InterEvolve 则使用具有多个阶段的奖励程序。每个阶段包含奖励、切换条件和可调参数。

例如双臂搬运任务可以设计为：

| 阶段 | 当前奖励重点 | 切换条件 |
|--------|--------|--------|
| 接近物体 | 减小手部与物体的距离 | 到达抓取区域 |
| 建立接触 | 稳定抓取与正确姿态 | 确认有效持握 |
| 搬运物体 | 物体靠近目标位置 | 抵达目标区域 |
| 释放 | 稳定放置与撤离 | 物体脱离夹爪 |

这个过程与第 038 讲的时间抽象有关，但 InterEvolve 的重点不同：它在测试时修改用于调用控制能力的奖励程序，而不重新训练各个 Option 的内部策略。

### 9.4 奖励如何变成控制器的 Latent Prompt？

论文实际使用了一个状态样本库，并对样本奖励进行偏向高奖励状态的加权聚合。

其核心表达为：

$$
z_{j,t}
=
\operatorname{proj}
\left(
\sum_{n=1}^{N}
\alpha_{j,n,t}B(s_n)
\right)
$$

权重满足：

$$
\alpha_{j,n,t}
\propto
\hat r_{j,n,t}
\exp(\beta\hat r_{j,n,t})
$$

其中 $j$ 是任务阶段，$n$ 是状态样本索引，$\beta$ 控制对高奖励状态的偏重程度。

这让系统能够通过新的奖励设计选择已有行为能力的不同组合。作者还为原本只感知机器人身体的 FB 模型增加了物体感知残差模块。

### 9.5 实验：冻结机器人控制器，究竟能提高多少成功率？

InterEvolve · 八类目标条件仿真任务



| method | 平均任务成功率 |
| --- | --- |
| 人工奖励 | 8% |
| 人工奖励+调参 | 18% |
| Agent 初始奖励 | 32.2% |
| Agent 奖励+调参 | 34.6% |
| InterEvolve | 86.5% |



最强固定奖励对照

# 34.6%

InterEvolve

# 86.5%

来源：论文 Table 2。八个任务家族等权平均，指标经过三次独立评估。上述均为仿真任务结果，不是真机成功率。

绝对提升达到 51.9 个百分点。

这组实验具有较好的研究价值，因为主要奖励程序对照使用同一套控制器。它说明仅靠优化固定奖励的数值权重，并不一定能够充分利用控制器已有能力。

### 9.6 消融实验：什么模块最重要？

| 实验配置 | 仿真成功率 |
|--------|--------|
| 完整 InterEvolve | **86.5%** |
| 移除数值参数优化 | 51.6% |
| 移除多阶段奖励程序 | 44.7% |
| 移除多场景评估 | 68.4% |
| 移除场景上下文 | 78.7% |

来源：论文 Table 3，各行分别移除完整系统中的一个模块。

其中，多阶段程序和参数优化的影响最明显。

不过，这并不意味着测试时适应不需要额外资源。

性能收益与额外计算成本

| 方法 | 成功率 | 单 GPU 时间 |
|--------|--------|--------|
| Agent 固定奖励 + 调参 | 34.6% | 0.6 h |
| InterEvolve | 86.5% | 2.1 h |

论文报告的每任务家族适应计算成本。完整方法耗费约 23 万 LLM Token。

所以，InterEvolve 并不是在机器人每一个 20 ms 控制周期内完成一次复杂的奖励搜索。

它使用较昂贵的测试时搜索找到适合新任务的程序，随后复用这个程序进行执行。

### 9.7 真机验证与研究边界

作者公开展示了 Unitree G1 的箱子搬运、推动、踢动以及外界干扰后的恢复行为。

**作者原始真机实验视频**

Unitree G1 · 搬运、推动、踢动及恢复

[查看实验](https://sirui-xu.github.io/InterEvolve/#deploy)

作者项目中部分实验使用机载感知，另有明确注明使用 Motion Capture 的实验，不能将全部演示都描述为纯机载视觉。

对于科研而言，本论文最有价值的启示是：**新任务适应并不一定发生在模型参数中，也可以发生在任务表示、奖励设计和技能组合机制中。**

---

## 十、最新论文案例二：Robust Successor Features

2026 年 9 月 25 日首发 · 11 月 4 日更新

**[Robust Successor Features](<https://arxiv.org/abs/2609.31016>)**

作者：Erik Nikulski、Yamen Habib、Vicenç Gomez、Anders Jonsson、Rubén Moreno-Bote、Javier Segovia-Aguas。

前面的经典 SF 理论有一个重要假设：

任务奖励可以改变，但环境动力学保持不变。

然而在实际机器人系统中，动力学经常发生变化。

例如，同一机械臂搬运不同重量的物体，或者同一种夹爪遇到不同摩擦材料，原来的未来特征预测就可能失效。

### 10.1 为什么 Reward Transfer 不能直接解决 Sim-to-Real？

假设机器人在仿真中学到：

$$
\psi_{\mathrm{sim}}^\pi(s,a)
$$

但真实环境存在不同的摩擦、负载或控制延迟：

$$
P_{\mathrm{real}}\neq P_{\mathrm{sim}}
$$

那么一般来说：

$$
\psi_{\mathrm{real}}^\pi(s,a)
\neq
\psi_{\mathrm{sim}}^\pi(s,a)
$$

此时即使真实任务的奖励权重 $w$ 完全已知：

$$
Q_{\mathrm{real}}^\pi
=
(\psi_{\mathrm{real}}^\pi)^\top w
$$

也不能简单用仿真中学习到的 $\psi_{\mathrm{sim}}^\pi$ 替代。

这就是传统后继特征在 Sim-to-Real 中的理论限制。

### 10.2 RSF 的改进思想

RSF 将环境动力学参数显式纳入后继特征表示。

可以用下面的工程化形式理解：

$$
\boxed{
\psi^\pi(s,a;\eta)
}
$$

其中 $\eta$ 表示环境动力学条件。

对于真实机器人，$\eta$ 在概念上可以包含：

$$
\eta=
[m,\mu,b,\Delta t,\ldots]
$$

分别对应质量、摩擦、阻尼、通信或控制延迟等。

新的价值预测为：

$$
\boxed{
Q^\pi_{w,\eta}(s,a)
=
\psi^\pi(s,a;\eta)^\top w
}
$$

注意，这是用于解释 RSF 工程思想的简化形式。原论文使用线性 MDP 的奖励及转移核特征化，并不是已经在真实机械臂上直接学习上述全部物理参数。

### 10.3 实验结果

随机 Gridworld · 奖励与动力学联合泛化



| method | 策略准确率 |
| --- | --- |
| USFA | 86.7% |
| 仅奖励变化训练 | 86.8% |
| 仅动力学变化训练 | 91.3% |
| 完整 RSF | 93.6% |



来源：原论文 Figure 3。策略准确率指学习策略与最优策略所选动作一致的状态比例，不是机器人 Episode 成功率。

其 Q 值预测误差也得到改善：

| 方法 | Q 值 MAE |
|--------|--------|
| USFA | 0.131 |
| RSF，仅奖励变化 | 0.186 |
| RSF，仅动力学变化 | 0.263 |
| 完整 RSF | **0.063** |

来源：论文 Figure 2。完整 RSF 与 USFA 使用相同的四个训练环境。

值得注意的是，仅动力学变化训练的版本虽然 Q 值误差最大，策略准确率却位居第二。

这说明在某些任务中，**价值函数的绝对预测误差与动作排序准确性并不完全一致**。

### 10.4 理论边界

论文目前的主要验证场景是小规模随机 Gridworld，测试时直接提供真实奖励和动力学参数。

因此，它提供的是奖励与动力学联合迁移的理论和初步实验依据，并没有证明能够处理真实机械臂的复杂接触动力学。作者也明确讨论了线性 MDP 表达能力与复杂机器人控制之间的差距。

这正是未来研究值得深入的地方：怎样从机器人实际观测中辨识有效的动力学表征，再与可迁移的后继特征结合？

---

## 十一、Successor Features 与 VLA、WAM、JEPA 有什么联系？

这是本讲最值得具身智能科研人员深入思考的部分。

| 模型 | 主要预测内容 | 主要用途 |
|--------|--------|--------|
| VLA | 给定任务的机器人动作 | 直接操作 |
| WAM | 未来世界状态及动作 | 预测与控制 |
| JEPA 世界模型 | 未来潜空间表征 | 状态预测与一致性分析 |
| Successor Features | 未来特征的折扣累计量 | 跨任务价值评价 |
| FB 行为模型 | 长期行为占用及任务条件策略 | 零样本奖励适应 |

假设一个 WAM 能够预测：

$$
\hat z_{t+1},\ldots,\hat z_{t+H}
$$

可以进一步从每个预测状态中提取任务相关特征：

$$
\phi(\hat z_{t+k})
$$

然后形成有限时域后继特征估计：

$$
\boxed{
\hat\psi_H(s_t,A_t)
=
\sum_{k=0}^{H-1}
\gamma^k\phi_{t+k}^{\mathrm{pred}}
}
$$

如果 WAM 能够同时预测操作完成度、碰撞风险、接触状态、位移误差和能耗代理量，那么就可以针对不同任务快速改变这些预测结果的评价权重。

但是，仅仅把 JEPA latent 直接乘上一个权重向量，并不能自动得到具有意义的 Successor Features。

潜变量必须保留与奖励有关的信息，并且需要通过监督、价值学习或其他表征学习机制建立正确关系。

### 11.1 长期价值 Head 能否减少逐步 Rollout 成本？

考虑两种不同的候选动作评价方法。

研究性架构示意。左侧假设自回归世界模型，右侧使用直接长期特征预测。后者有机会减少逐步展开，但是否真正降低时延与预测误差需要实际实验。

两种方法不一定要互相替代。

显式世界模型能够保留时间顺序和中间状态信息，适合详细物理验证；SF Head 可以提供更加紧凑的长期价值预测，适合快速候选筛选。

一种可能的组合是先用 SF 筛掉明显不符合任务偏好的候选动作，再使用世界模型对少数剩余动作进行细粒度验证。

---

## 十二、工程实践：怎样在冻结的 π0.5 上实现一个 SF 实验？

对于已有的机器人示教或 rollout 数据，可以先不修改 VLA 主干。

### 12.1 构造任务相关特征

例如在搬运任务中记录：

| 特征 | 物理意义 | 实际来源 |
|--------|--------|--------|
| Goal Progress | 目标位置接近程度 | 物体位姿估计 |
| Completion | 是否完成任务 | 独立成功检测器 |
| Contact Cost | 非预期接触程度 | 力传感器或仿真状态 |
| Energy Cost | 动作能耗 | 电机功率或代理指标 |
| Smoothness Cost | 动作不连续程度 | 关节速度、加速度日志 |

假设控制频率为 20 Hz，可以在每个底层执行周期提取特征，再将它们对齐至 VLA 的动作块。

特别注意，成功奖励如果只应计算一次，就应使用完成事件，而不是在成功状态持续存在期间每一步重复累计。

### 12.2 采用已有策略采集训练数据

```python
transition = {
    "observation": obs,
    "action_chunk": action_chunk,

    "features": [
        goal_progress,
        completion_event,
        -contact_cost,
        -energy_cost,
        -smoothness_cost,
    ],

    "next_observation": next_obs,
    "duration_steps": executed_steps,
    "terminated": task_done,
    "policy_id": policy_id,
}
```

如果动作块包含多个底层控制周期，应先计算块内部的折扣特征：

$$
\Phi_t=
\sum_{k=0}^{H-1}\gamma^k\phi_{t+k}
$$

对于实际执行长度为 $H$ 的动作块，其 SF Bellman Target 为：

$$
\boxed{
y^\psi
=
\Phi_t+
(1-d_t)\gamma^H
\psi_{\mathrm{target}}(s_{t+H},A')
}
$$

这里 $d_t$ 是任务终止标记。

与第 038 讲的 SMDP 一样，如果动作块持续时间发生变化，必须使用实际执行步数对应的折扣，而不能忽略物理时间尺度。

### 12.3 使用 SF 选择候选 Action Chunk

```python
import torch

# K 个 VLA 候选动作块
candidates = vla.sample_actions(
    observation,
    num_samples=8
)

# 对每个候选预测未来累计特征
# [K, feature_dim]
psi = sf_network(
    observation,
    candidates
)

# 当前任务的奖励权重
weights = torch.tensor(
    [5.0, 10.0, 3.0, 0.5, 1.0],
    device=psi.device
)

scores = psi @ weights

best_index = scores.argmax()
best_action = candidates[best_index]
```

上述代码假设训练数据能够覆盖候选动作，而且 SF 网络已经得到充分校准。

真实部署还必须对动作进行可达性、碰撞、接触和设备限制检查。

尤其不能把奖励中的软惩罚直接当成硬安全约束。

---

## 十三、科研实验设计：怎样证明是后继特征提高了任务迁移能力？

建议将实验重点放在同一物理任务下的奖励变化，而不是一开始就尝试完全不同的机器人任务。

### 13.1 推荐的实验任务组合


*原对话图组待补。*


**任务 A：快速搬运**

优先减少任务耗时，测试机器人是否能复用高速动作能力。


*原对话图组待补。*


**任务 B：平稳搬运**

强调末端运动平滑性、杯子倾角及加速度约束。


*原对话图组待补。*


**任务 C：易碎物体搬运**

增加接触冲击与夹持压力惩罚，观察是否能够快速迁移。

教学实验场景参考图，不属于 InterEvolve 或 RSF 原论文实验。

### 13.2 对照方法设计

| 实验组 | 方法 | 验证目标 |
|--------|--------|--------|
| A | 原始冻结 VLA | 不进行任务适应 |
| B | 每任务独立 Critic | 普通强化学习基线 |
| C | 奖励条件化 Critic | 多任务价值学习基线 |
| D | SF + 候选动作筛选 | 特征分解的价值 |
| E | SF + GPI | 多策略知识复用收益 |
| F | Dynamics-Conditioned SF | 动力学变化时的迁移能力 |

其中，C 组非常重要。

如果只比较 SF 与每个任务从头训练的 Critic，那么实验可能只是证明了多任务共享数据有用，而没有证明 SF 的显式因子分解优于普通奖励条件化网络。

### 13.3 实验数据怎样划分？

建议的奖励空间划分

训练任务

插值测试

外推测试

教学实验设计。应区分未见奖励组合的插值泛化与超出训练奖励范围的外推泛化。

还可以进一步改变物体质量、摩擦系数及机器人控制延迟，构造奖励变化与动力学变化的联合测试集。

### 13.4 主要评价指标

| 指标 | 科研价值 |
|--------|--------|
| Zero-Shot Success Rate | 不进行新任务参数更新时的成功率 |
| Normalized Return | 新奖励下的累计回报 |
| Reward Prediction Error | 预测与真实回报的误差 |
| Action Ranking Accuracy | 候选动作价值排序质量 |
| Adaptation Interaction Steps | 适应新任务需要多少真实交互 |
| Test-Time Compute | 新任务适应与候选筛选的额外计算 |
| Constraint Violation Rate | 是否产生过度接触或其他违规 |

不要只报告一个新的任务成功率。更重要的是证明：在相同预训练数据、候选动作数量和计算预算下，SF 是否减少了新任务所需的在线训练成本。

---

## 十四、一个特别重要的科研问题：SF 能否处理长时序任务顺序？

假设两个任务：

- 先抓红色物体，再抓蓝色物体。
- 先抓蓝色物体，再抓红色物体。

如果特征只记录：

$$
\phi=
[\text{抓取红色物体},\text{抓取蓝色物体}]
$$

那么在不考虑折扣顺序差异时，两条轨迹可能拥有相同的累计特征。

即使考虑折扣，这种表示也未必能够可靠、完整地表达任务要求的顺序关系。

因此 SF 的核心问题不仅在于预测准确性，还在于**特征是否充分表达任务结构**。

一种解决思路是增加任务进度状态：

$$
\tilde s_t=(s_t,m_t)
$$

其中 $m_t$ 表示当前任务阶段或历史完成情况。

再学习：

$$
\psi^\pi(\tilde s_t,a_t)
$$

这样，机器人可以区分当前场景看起来相同、但历史任务进度不同的两个状态。

这与第 038 讲的层次强化学习、第 039 讲的时序逻辑具有直接联系，也为 Memory 与 Zero-Shot RL 的结合提供了一条值得研究的路径。

---

## 十五、常见误区与工程 Debug

| 常见误区或故障 | 正确理解与排查方向 |
|--------|--------|
| SF 能迁移到任何新任务 | 新奖励必须能够被已有特征充分表示 |
| 更换奖励权重即可得到最优策略 | 还需要可靠的策略改进与足够的动作覆盖 |
| 无奖励预训练等于完全无监督 | 仍然依赖交互数据、探索、表示学习目标和训练机制 |
| SF 可以天然解决 Sim-to-Real | 环境动力学变化会改变未来特征 |
| Critic 预测很准，所以策略必然很好 | 还需要检查候选动作排序和实际控制结果 |
| SF 不需要 Memory | 部分可观测和任务顺序问题仍需要历史状态 |
| Test-Time Adaptation 就没有计算成本 | 可能将训练成本转移到奖励搜索和推理阶段 |
| FB 能创造任意新技能 | 其行为能力仍受预训练经验与控制器能力约束 |

特别值得注意的是，如果 SF 网络在改变任务权重后仍然总是选择同一种动作，应检查特征表示是否发生退化、不同候选动作的特征预测是否过于相似，以及新任务权重是否真的处于模型能够表达的行为空间内。

---

## 十六、课后思考题

**第 1 题：后继特征价值计算**

已知：

$$
\psi=[0.8,-2,-0.5]
$$

$$
w=[10,0.5,2]
$$

当前任务对应的 Q 值是多少？

5

6

8

10

---

**第 2 题：动力学迁移**

机器人已经学会搬运质量为 0.5 kg 的物体。现在换成质量为 2 kg 的物体，而任务奖励完全不变，原来的 Successor Features 是否一定仍然有效？

一定有效，因为奖励没有改变

不一定，因为动力学变化会影响未来累计特征

**第 3 题：科研开放题**

假设已经拥有冻结的 $\pi_{0.5}$、一个 JEPA 世界模型以及大量不同任务的 rollout。现在希望增加一个 Successor Feature Head，实现对未知奖励权重的快速适应。

请设计：

1. 任务相关特征及其物理数据来源。
2. SF 网络的输入、输出张量和 Bellman Target。
3. SF 与显式世界模型的候选动作评价方式。
4. 普通任务条件 Critic 与 SF 的公平对照。
5. 处理长时序任务顺序及动力学分布变化的方法。

重点思考：如果机器人可以在不重新训练 VLA 的情况下适应新的奖励，真正发生学习和知识复用的是哪个模块？

---

## 十七、参考文献与阅读顺序

| 文献 | 阅读重点 |
|--------|--------|
| Dayan, 1993. [Improving Generalization for Temporal Difference Learning: The Successor Representation](<https://doi.org/10.1162/neco.1993.5.4.613>) | 后继表征理论起源 |
| Barreto et al., NeurIPS 2017. [Successor Features for Transfer in Reinforcement Learning](<https://arxiv.org/abs/1606.05312>) | SF、GPI 与迁移理论保证 |
| Touati &amp; Ollivier, NeurIPS 2021. [Learning One Representation to Optimize All Rewards](<https://arxiv.org/abs/2103.07945>) | Forward-Backward 与零样本 RL |
| Myers et al., 2025. [Temporal Representation Alignment](<https://arxiv.org/abs/2502.05454>) | 后继特征与机器人指令组合泛化 |
| Lin et al., 2026-10-01. [InterEvolve](<https://arxiv.org/abs/2610.02196>) · [官方项目](<https://sirui-xu.github.io/InterEvolve/>) | 人形机器人测试时奖励程序适应 |
| Nikulski et al., 2026-09-25. [Robust Successor Features](<https://arxiv.org/abs/2609.31016>) | 奖励与动力学联合迁移 |

人物关系原始资料：[André Barreto 学术主页](<https://lncc.br/~amsb/publications_sel.html>)、[University of Alberta 强化学习学术网络介绍](<https://www.ualberta.ca/en/folio/2026/01/ai-visionary-to-receive-honorary-degree.html>)、[Sirui Xu 个人主页](<https://sirui-xu.github.io/>)、[Liang-Yan Gui 学术主页](<https://lgui.cs.illinois.edu/>)。

建议优先精读 Barreto 2017 年论文的理论部分，再阅读 InterEvolve 的 Method 与 Ablation。这样能够完整理解从数学理论到现代具身智能工程系统的演进过程。

---

**一句话总结：** Successor Features 通过将未来行为结果与任务奖励权重分离，让机器人能够复用已经学习到的长期预测知识；Forward-Backward Representation 进一步发展出可由奖励驱动的通用行为模型，使新任务适应有机会从昂贵的策略重新训练转向更加灵活的奖励设计与技能组合。
