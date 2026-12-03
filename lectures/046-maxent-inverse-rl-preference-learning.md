# 第046讲｜逆强化学习（IRL）、最大熵原理与人类偏好学习：如何让机器人从示教中学会“什么是好的行为”？

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 28 日

难度 ★★★★★  建议学习 25–30 分钟  前置：BC、Offline RL、Bellman 方程、Flow Matching、Successor Features

上一讲介绍了 Successor Features，研究如何将机器人已经学会的行为知识与任务奖励分离。但那套理论仍然有一个前提：我们知道人类希望优化怎样的奖励。

现实中，这个前提经常不成立。

例如，利用双臂遥操作系统采集插接示教数据时，人类操作者会主动减速、调整插头姿态、避免横向挤压，并在对齐失败时重新尝试。

但是，LeRobot 数据集通常只记录图像、机器人状态和动作，并没有明确记录：

- 人类为什么在这里减速？
- 为什么选择调整姿态而不是继续插入？
- 哪些失败是不可接受的，哪些中间偏差可以容忍？
- 如果存在多种成功方式，人类更偏好哪一种？

Behavior Cloning 学习的是人类做了什么，而今天的逆强化学习试图进一步理解：**人类为什么这样做，以及怎样利用这些知识评价机器人自己生成的新动作。**

本期重点分析两篇约两个月前发布的研究，其中 PreferenceFlow 尤其值得从事 VLA 后训练的研究人员精读。

**论文一：[PHIRL: Aligning Learned Rewards with Task Progress for Inverse Reinforcement Learning](<https://arxiv.org/abs/2609.31855>)**

2026-09-25 · Hang Yu、James Staley、Elaine Short 等

将人类示教与任务进度反馈结合，缓解传统 IRL 学习到错误奖励以及 Reward Hacking 的问题。

---

**论文二：[PreferenceFlow: Test-Time Guidance of Flow-Matching Robot Policies from Human Interventions](<https://arxiv.org/abs/2609.36872>)**

2026-09-29 · 西湖大学 · Yiqi Tang、Diyuan Shi、Runze Li、Donglin Wang

使用人类接管行为训练 Preference Model，在冻结 π0.5 主干的情况下，通过偏好梯度改善真机插接动作。

---

## 一、理论起源、学术派系与人物关系网

### 1.1 逆强化学习是怎样发展起来的？

| 时间 | 代表研究 | 理论贡献 |
|--------|--------|--------|
| 1960 年代 | Inverse Optimal Control | 从已观察到的控制行为反推优化目标 |
| 2000 | Andrew Ng、Stuart Russell | 将 IRL 系统形式化为 MDP 中的奖励反演问题 |
| 2004 | Pieter Abbeel、Andrew Ng | Apprenticeship Learning，基于特征匹配的示教学习 |
| 2008 | Brian Ziebart、Drew Bagnell 等 | Maximum Entropy IRL |
| 2010 | Ziebart 等 | Maximum Causal Entropy，处理序列决策中的因果信息 |
| 2016 | Ho、Ermon | GAIL，以对抗学习匹配专家行为分布 |
| 2017 | Christiano 等 | 从人类轨迹偏好中学习奖励并进行深度 RL |
| 2018 | Fu、Luo、Levine | AIRL，研究对抗式奖励学习及奖励迁移 |
| 2026 | PHIRL、PreferenceFlow | 任务进度监督与冻结生成策略的偏好引导 |

其中，Ng 与 Russell 在 2000 年的论文已经明确指出逆强化学习存在一个核心理论困难：能够解释相同专家行为的奖励函数可能有很多种。

### 1.2 五位重点人物及学术关系

![原讲义教学示意图 1](assets/046/diagram-1.svg)

依据研究者公开履历、大学官方主页与原始论文整理的教学关系图。

**Andrew Ng 与 Stuart Russell：** 两人在 UC Berkeley 合作完成了 2000 年经典 IRL 研究。此时的核心问题还不是训练大型神经网络，而是寻找能够使专家策略成为最优策略的奖励函数集合。

**Pieter Abbeel：** 在 Stanford 攻读博士期间由 Andrew Ng 指导，2008 年博士毕业后加入 Berkeley。其博士阶段的学徒学习研究后来发展为深度强化学习、机器人模仿学习以及产业机器人学习的重要技术路线。

**Brian Ziebart：** 在 CMU 攻读博士期间由 Drew Bagnell 与 Anind Dey 共同指导，2008 年发表 MaxEnt IRL 论文，2010 年博士论文进一步发展最大因果熵原理。他的研究尤其重视如何通过概率模型解释人类不完全确定的行为。

**Elaine Short：** Tufts University AABL 实验室负责人。PHIRL 第一作者 Hang Yu（余航）的个人主页确认了与 Short 的导师关系，并记录其在 ABB Robotics 参与双臂 VLA 研究的经历。该团队此前已经在 RO-MAN 2024 研究任务进度作为人类反馈信号，因此 PHIRL 并非孤立选题，而是已有研究方向的延续。

国内方面，PreferenceFlow 的四位作者均来自西湖大学。王东林是该校 Machine Intelligence Lab（MiLAB）的创始负责人。其学术履历包括西安交通大学、University of Calgary 和 New York Institute of Technology。论文共同署名与实验室归属可以确认，但不据此推断其他作者的具体师承。

### 1.3 三条学术路线的区别

| 路线 | 核心问题 | 代表方法 |
|--------|--------|--------|
| 经典奖励反演 | 什么奖励可以解释专家行为？ | IRL、MaxEnt IRL |
| 行为分布匹配 | 怎样使机器人行为像专家？ | GAIL、对抗模仿学习 |
| 显式人类反馈 | 哪个行为更好？怎样纠正已有策略？ | Preference Learning、PHIRL、PreferenceFlow |

第三条路线尤其符合当前具身智能的发展阶段：基础 VLA 已经具备一定操作能力，研究者不一定需要从零训练机器人，而是需要利用有限的人类反馈改善已有能力。

---

## 二、从工程问题出发：BC、RL、IRL 到底有什么不同？

假设你使用 RM65-B 双臂机器人完成插接任务，并已经获得一批遥操作示教数据。

### Behavior Cloning

给定观测与人类动作：

$$
\mathcal D_E=\{(o_t,a_t^E)\}
$$

学习：

$$
\boxed{
\pi_\theta(o_t)\approx a_t^E
}
$$

在实际训练中，`o_t` 可以包含三路相机图像、本体状态和任务语言，`a_t^E` 是人类遥操作产生的关节动作。

它不需要显式奖励函数，但面对未见过的错误状态，可能缺少恢复经验。

### Reinforcement Learning

人为规定奖励：

$$
r_t=
10\mathbf1_{\mathrm{success}}
-\lambda_f F_t
-\lambda_e e_t
$$

然后优化：

$$
\boxed{
\pi^*=\arg\max_\pi
\mathbb E_\pi
\left[\sum_t\gamma^tr_t\right]
}
$$

这里 $F_t$ 可以是经过归一化的非预期接触力指标，$e_t$ 可以是末端对齐误差。

困难在于：人工选择的奖励可能无法完整表达任务目标。

### Inverse Reinforcement Learning

不直接告诉机器人正确奖励，而是根据专家行为反推：

$$
\boxed{
\mathcal D_E\longrightarrow
\hat r_\phi
\longrightarrow
\pi^*
}
$$

三种学习方法的信息流

IRL 的关键是将示教中隐含的优化目标显式提取出来，再用于策略评价或优化。

对于现代 VLA，IRL 和偏好学习不一定需要重新训练整个策略，也可以仅训练一个辅助评价网络。

---

## 三、核心理论一：从专家轨迹中反推奖励函数

假设机器人任务的奖励可以表达为：

$$
\boxed{
r_w(s,a,s')=w^\top\phi(s,a,s')
}
$$

其中 $\phi$ 是物理特征，$w$ 是未知的奖励权重。

以插接任务为例：

$$
\phi_t=
\begin{bmatrix}
\text{任务进度}\\
-\text{对齐误差}\\
-\text{非预期接触}\\
-\text{动作开销}
\end{bmatrix}
$$

这些特征在工程中的来源如下。

| 特征 | 真实数据来源 |
|--------|--------|
| 任务进度 | 插入深度、视觉位姿或任务阶段 |
| 对齐误差 | FK、物体位姿估计、相对坐标 |
| 非预期接触 | 力传感器、触觉、经验证的接触估计 |
| 动作开销 | 关节速度、加速度、控制命令 |

如果人类专家确实在优化这一类特征，那么我们希望专家策略的期望回报至少不低于其他候选策略：

$$
\boxed{
J_w(\pi_E)\geq J_w(\pi)
}
$$

结合第 045 讲的后继特征思想，可以定义策略的期望折扣累计特征：

$$
\mu(\pi)=
\mathbb E_\pi
\left[
\sum_{t=0}^{T-1}
\gamma^t\phi_t
\right]
$$

于是：

$$
J_w(\pi)=w^\top\mu(\pi)
$$

因此：

$$
\boxed{
w^\top
\left[
\mu(\pi_E)-\mu(\pi)
\right]\geq0
}
$$

这就是经典 IRL 中非常重要的约束形式。

**工程含义：** 将专家执行和机器人执行的物理结果进行比较，就可以为未知奖励权重提供约束。

例如专家经常为了减少碰撞而选择稍长的路径，那么从数据中可以推断，碰撞惩罚可能比额外运动开销更重要。

### 3.1 经典学徒学习的理论价值

Abbeel 和 Ng 的研究表明，在奖励可以通过已知特征线性表达等条件下，即使无法恢复专家真实的奖励，也可以通过匹配特征期望获得接近专家的任务表现。

如果：

$$
\|\mu(\pi_E)-\mu(\pi)\|_2\leq\varepsilon
$$

并且：

$$
\|w\|_2\leq1
$$

那么由 Cauchy–Schwarz 不等式：

$$
\begin{aligned}
|J_w(\pi_E)-J_w(\pi)|
&=|w^\top(\mu_E-\mu_\pi)|\\
&\leq\|w\|_2\|\mu_E-\mu_\pi\|_2\\
&\leq\varepsilon
\end{aligned}
$$

所以，匹配专家的长期特征结果，可以限制一类未知奖励下的表现差距。

但是，这一保证依赖于所选特征能够充分描述任务。遗漏接触力、抓取稳定性等重要物理量时，匹配已有特征并不意味着真正学会了专家行为。

---

## 四、核心理论二：为什么奖励函数无法唯一辨识？

这是 IRL 最重要的理论边界。

假设机器人抓取杯子时，人类专家总是选择较慢但平稳的轨迹。

我们可能构造三种奖励解释：

| 奖励解释 | 人类行为产生的原因 |
|--------|--------|
| A | 人类希望避免液体洒出 |
| B | 人类希望减少机械振动 |
| C | 人类希望避免附近物体碰撞 |

如果所有示教都来自同一个环境，这三种奖励可能产生非常相似的动作。

因此：

$$
\pi_{r_1}^*=\pi_{r_2}^*
$$

并不意味着：

$$
r_1=r_2
$$

### 4.1 Potential-Based Reward Shaping

设原始奖励为 $r$，构造新奖励：

$$
\boxed{
r'(s,a,s')
=
r(s,a,s')
+\gamma\Phi(s')-\Phi(s)
}
$$

其中 $\Phi(s)$ 是某个有界势函数。

对一段轨迹求折扣累计奖励：

$$
\begin{aligned}
G'
={}&\sum_{t=0}^{T-1}\gamma^tr_t\\
&+\sum_{t=0}^{T-1}
\gamma^t
[\gamma\Phi(s_{t+1})-\Phi(s_t)]
\end{aligned}
$$

后面一项会发生望远镜求和：

$$
\boxed{
G'=G-\Phi(s_0)+\gamma^T\Phi(s_T)
}
$$

如果满足无限折扣时域下的有界性条件，或者有限 Episode 中正确处理终止势函数，额外部分可以不改变策略排序。

这说明两种数值明显不同的奖励，可能对应同一个最优策略。

### 4.2 对科研有什么实际影响？

如果你训练了一个 Reward Model，并成功复现了人类示教，不应该直接在论文中宣称：

> 模型恢复了人类真实的操作意图。

更加严谨的结论应该是：

模型学习到了一种能够解释现有专家行为，并在所测试的任务条件下支持有效策略优化的奖励表示。

如果要进一步证明奖励的可迁移性，需要改变物体、环境动力学、初始状态和任务要求，测试这种奖励能否继续引导合理行为。

---

## 五、核心理论三：最大熵逆强化学习（MaxEnt IRL）

人类示教并不总是完全一致的。

机器人执行同一抓取任务时，人类可能从左侧接近，也可能从右侧接近。两者都可以成功，只是操作路径略有差别。

如果普通 IRL 强制所有专家轨迹都必须是唯一的最优轨迹，就很难解释这种合理的行为多样性。

Ziebart 等人在 2008 年提出使用最大熵原则，对可能的专家行为建立概率分布。

### 5.1 从轨迹奖励构造概率分布

考虑固定起点、确定性动力学及有限可行轨迹集合。

一条轨迹：

$$
\tau=(s_0,a_0,\ldots,s_T)
$$

其累计奖励定义为：

$$
R_w(\tau)=w^\top f(\tau)
$$

其中 $f(\tau)$ 是累计特征。

在采用均匀可行轨迹基准测度的简化形式下：

$$
\boxed{
P_w(\tau)=
\frac{
\exp(R_w(\tau)/\alpha)
}{
Z(w)
}
}
$$

配分函数：

$$
Z(w)=
\sum_{\tau'}
\exp(R_w(\tau')/\alpha)
$$

其中 $\alpha>0$ 是温度参数。

它控制机器人行为模型对奖励差异的敏感程度。

奖励较高的轨迹出现概率更大，但奖励较低的可行轨迹也不一定被完全排除。

### 5.2 数值算例：人类为什么不总走最优路径？

假设机器人存在三条可行路径：

![原讲义教学示意图 2](assets/046/diagram-2.svg)

教学自绘。三条路径都可到达目标，但具有不同的运动开销与安全裕度。

假设累计奖励分别为：

$$
R_A=4,\qquad R_B=3,\qquad R_C=1
$$

取 $\alpha=1$，则：

$$
P(A)=
\frac{e^4}{e^4+e^3+e^1}
\approx70.5\%
$$

$$
P(B)\approx25.9\%,\qquad
P(C)\approx3.5\%
$$

这比强制专家永远执行路径 A 更符合存在操作噪声和多种有效路径的示教数据。

### 交互实验：温度如何影响专家行为分布？

温度参数 α

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0.1 to 5
>
> **Step:** 0.1

温度趋近零时，模型越来越偏向奖励最高的轨迹；温度增加时，行为分布更加分散。它是行为概率模型的参数，不是机器人的物理温度。

---

## 六、核心理论四：MaxEnt IRL 怎样真正训练奖励网络？

设专家数据集包含 $N$ 条轨迹：

$$
\mathcal D_E=
\{\tau_1,\ldots,\tau_N\}
$$

通过最大化专家轨迹的对数似然，学习奖励权重：

$$
\mathcal L(w)=
\frac1N\sum_{i=1}^N
\log P_w(\tau_i)
$$

代入上一节的概率定义：

$$
\mathcal L(w)
=
\frac{w^\top\bar f_E}{\alpha}
-\log Z(w)
$$

其中：

$$
\bar f_E=
\frac1N\sum_{i=1}^Nf(\tau_i)
$$

进一步求梯度：

$$
\boxed{
\nabla_w\mathcal L
=
\frac1\alpha
\left[
\bar f_E-
\mathbb E_{\tau\sim P_w}
[f(\tau)]
\right]
}
$$

这就是 MaxEnt IRL 中极为重要的学习信号：

**专家实际表现出的累计特征，与当前奖励模型所诱导的行为特征之间的差距。**

### 6.1 用机器人数据代入计算

假设专家插接轨迹的平均特征为：

$$
\bar f_E=[0.9,-0.2,-0.1]
$$

三个分量分别表示任务进度、运动开销和接触冲击。

当前奖励模型生成的轨迹特征为：

$$
\bar f_\pi=[0.6,-0.5,-0.4]
$$

取 $\alpha=1$，则：

$$
\nabla_w\mathcal L
=
[0.3,0.3,0.3]
$$

如果学习率为：

$$
\eta=0.1
$$

奖励权重更新为：

$$
\boxed{
w_{\mathrm{new}}
=
w_{\mathrm{old}}+
[0.03,0.03,0.03]
}
$$

由于代价特征已经带负号，增加相应权重意味着提高对运动开销和接触冲击的惩罚。

这个过程使新的奖励模型更倾向于解释专家较高进度、较低代价的行为特征。

### 6.2 为什么 IRL 训练通常比 BC 更复杂？

IRL 的内外层优化循环

**当前奖励模型 $r_\phi$**

**内层：优化机器人策略**

使用当前奖励执行 RL 或规划

**机器人产生新 Rollout**

**外层：更新奖励模型**

比较机器人行为与专家行为

重复策略优化与奖励学习

BC 通常直接学习专家动作，而经典 IRL 往往需要反复执行策略优化与奖励更新。

在真实机器人上，这意味着额外的交互时间、训练资源和安全成本。

这也是后来的 GAIL、AIRL、离线 IRL 和直接偏好引导方法持续改进的原因之一。

---

## 七、核心理论五：Maximum Causal Entropy 为什么重要？

前面的轨迹分布比较适合确定性、有限轨迹集合的教学情况。

但真实机器人存在随机性。

例如机器人插入插头时，可能因为微小的摩擦差异发生不同接触结果。机器人能够选择动作，却不能任意选择环境接下来产生的随机状态。

因此不能简单地通过给完整轨迹加权，让策略拥有预先知道未来随机结果的能力。

Maximum Causal Entropy 将熵正则化放到实际可执行的因果策略上。

典型目标为：

$$
\boxed{
J(\pi)=
\mathbb E_\pi
\left[
\sum_t\gamma^t
\left(
r_t+\alpha\mathcal H(\pi(\cdot|s_t))
\right)
\right]
}
$$

对于离散动作，可以得到 Soft Bellman 关系：

$$
Q(s,a)=
r(s,a)+\gamma
\mathbb E_{s'}[V(s')]
$$

$$
\boxed{
V(s)=\alpha\log
\sum_a\exp(Q(s,a)/\alpha)
}
$$

对应策略：

$$
\boxed{
\pi^*(a|s)=
\exp\left(
\frac{Q(s,a)-V(s)}{\alpha}
\right)
}
$$

这与之前学习的 Soft Actor-Critic 具有密切联系。

区别在于，SAC 通常假设奖励已经给定，而 Maximum Causal Entropy IRL 希望进一步利用专家行为学习奖励。

在连续机器人动作空间中，动作求和需要变成相应积分，并使用合适的动作分布参数化或近似求解方法。

---

## 八、GAIL 与 AIRL：模仿专家不等于恢复专家奖励

GAIL（Generative Adversarial Imitation Learning）是逆强化学习与对抗学习结合的重要发展。

假设判别器：

$$
D_\omega(s,a)
$$

表示某个状态动作对来自专家数据的概率。

一种常用的 GAIL 目标写法为：

$$
\boxed{
\min_\pi\max_D
\mathbb E_{\pi_E}[\log D(s,a)]
+
\mathbb E_\pi[\log(1-D(s,a))]
-\lambda\mathcal H(\pi)
}
$$

判别器努力区分专家和机器人，机器人策略则努力产生更像专家的行为。

![原讲义教学示意图 3](assets/046/diagram-3.svg)

教学自绘的 GAIL 数据流。判别器主要用于训练期间的行为分布匹配，不一定是可以独立迁移到其他环境的任务奖励。

AIRL 则进一步研究怎样从判别结构中分离奖励与势函数。

一种经典结构：

$$
\boxed{
f_{\phi,\psi}(s,a,s')
=
g_\phi(s,a)+\gamma h_\psi(s')-h_\psi(s)
}
$$

其中 $g_\phi$ 表示尝试恢复的奖励部分，$h_\psi$ 表示势函数部分。

在相应理论假设下，这种结构有助于恢复更加可迁移的奖励；不能将这种结论无条件扩展到任意部分可观测、非最优示教的机器人任务。

| 方法 | 更侧重什么？ |
|--------|--------|
| BC | 直接拟合专家动作 |
| MaxEnt IRL | 用概率模型解释专家轨迹 |
| GAIL | 匹配专家与机器人行为分布 |
| AIRL | 学习具有一定可迁移性的奖励结构 |
| Preference Learning | 利用显式人类比较学习评价标准 |

---

## 九、核心理论六：为什么比较两个动作，比直接设计奖励更容易？

假设机器人生成了两个插接动作块。

动作块 A：继续向前推动插头。

动作块 B：先稍微退出，重新调整姿态，再完成插入。

人类通常很容易判断 B 更合理，但很难明确告诉机器人：

B 的奖励究竟应该是 3.2、7.8，还是 12.5。

因此可以不要求人类提供绝对奖励，只提供：

$$
A_B\succ A_A
$$

即 B 优于 A。

这就是 Preference Learning（偏好学习）的基本监督形式。

### 9.1 Bradley–Terry 偏好模型

设奖励模型为两段行为分别输出：

$$
R_\phi(\tau_A),\qquad R_\phi(\tau_B)
$$

那么可以使用：

$$
\boxed{
P_\phi(\tau_B\succ\tau_A)
=
\frac{\exp(R_\phi(\tau_B))}
{\exp(R_\phi(\tau_A))+\exp(R_\phi(\tau_B))}
}
$$

也可以写成 Sigmoid：

$$
\boxed{
P_\phi(\tau_B\succ\tau_A)
=
\sigma\left(
R_\phi(\tau_B)-R_\phi(\tau_A)
\right)
}
$$

如果 B 的分数为 2，A 的分数为 0.5：

$$
P(B\succ A)=\sigma(1.5)\approx81.8\%
$$

这里的 81.8% 是模型对偏好标签的预测概率，不是插接成功率。

### 交互实验：两个动作的偏好概率

动作 A · 继续推进

> **Slider**
>
> Current value unavailable.
>
> **Range:** -3 to 3
>
> **Step:** 0.1

动作 B · 重新对齐

> **Slider**
>
> Current value unavailable.
>
> **Range:** -3 to 3
>
> **Step:** 0.1

偏好 A 的概率

# %

偏好 B 的概率

# %

尝试让两个分数相等，偏好概率便是 50%。模型依据的是分数差，而不是某个动作分数的绝对大小。

### 9.2 训练损失

如果人类标记 B 优于 A，那么负对数似然为：

$$
\boxed{
\mathcal L_{\mathrm{pref}}
=
-\log\sigma
\left(
R_\phi(\tau_B)-R_\phi(\tau_A)
\right)
}
$$

当模型正确地认为 B 更好时，损失较小；如果错误地认为 A 更好，损失较大。

对于 VLA Action Chunk，可以直接使用：

$$
F_\phi(o_t,A_t)
$$

评价从同一个初始观测生成的动作块，而不必先获得整条执行轨迹的所有奖励。

这种监督形式也是本期 PreferenceFlow 论文的理论基础。

---

## 十、最新论文案例一：PHIRL——机器人如何从人类任务进度中学习奖励？

2026-09-25 · Tufts AABL 等联合研究 · arXiv 预印本

**[PHIRL: Aligning Learned Rewards with Task Progress for Inverse Reinforcement Learning](<https://arxiv.org/abs/2609.31855>)**

### 10.1 为什么只使用专家示教还不够？

假设机器人学习将一个物体从桌面拿起，再放入指定容器。

专家轨迹中包含接近、抓取、抬升和放置等动作，但普通 IRL 有可能错误地将“抬升”学习为主要奖励来源。

于是机器人反复抬起物体，再将其放下，却始终不完成最终放置。

这种行为属于 Reward Hacking：机器人获得了较高的学习奖励，却没有真正完成任务。

PHIRL 引入任务进度标注，试图消除这种奖励歧义。

PHIRL 作者原始资料

**Figure 1 · 原始方法架构**

示教轨迹、进度标注、对抗奖励学习、四类奖励对齐监督与 VLM 反馈。

[查看作者原始架构图](<https://arxiv.org/html/2609.31855v1/PHIRL_pipeline_low_res_anon.png>)

---

**Figure 2 · 实验与消融结果**

Lift、PickPlaceCan，以及不同示教质量和标注比例下的实验结果。

[查看作者原始实验图](<https://arxiv.org/html/2609.31855v1/Results/Results.png>)

本次已打开并核验上述两张原始图片。保留准确的原图链接，不用其他论文图片代替。

### 10.2 四类进度监督有什么工程意义？

根据论文原始方法图，PHIRL 使用以下四类信息约束奖励模型：

| 监督维度 | 工程直觉 |
|--------|--------|
| Reward | 让奖励与任务进展信息相匹配 |
| Delta | 关注进展变化 |
| Potential | 约束状态势函数与累计进度的关系 |
| Completion | 对真正完成任务提供额外监督 |

论文还探索使用 VLM 为新生成的轨迹提供进度标注，以增加奖励对齐数据。

### 10.3 用一个数值例子理解任务进度奖励

设机器人当前任务进度：

$$
p_t\in[0,1]
$$

为了理解这种思想，我们构造一个简单教学奖励：

$$
\boxed{
r_t=p_{t+1}-p_t
}
$$

注意，这不是 PHIRL 全部损失函数的复现，而是解释进度变化为何有助于缓解奖励漏洞。

假设机器人反复抬起、放下物体。

反复操作为何会导致 Reward Hacking？



| step | 任务进度 | 错误奖励的累计量（示意） |
| --- | --- | --- |
| 开始 | 0% | 0 |
| 抬起1 | 50% | 20 |
| 放下1 | 0% | 20 |
| 抬起2 | 50% | 40 |
| 放下2 | 0% | 40 |
| 抬起3 | 50% | 60 |
| 放下3 | 0% | 60 |



教学构造数据。机器人不断获得错误的抬升奖励，但最终任务进度仍为零。

采用进度差分后：

| 动作 | 进度变化 | 即时进度奖励 |
|--------|--------|--------|
| 抬起 | 0 → 0.5 | \+0.5 |
| 放下 | 0.5 → 0 | −0.5 |
| 再次抬起 | 0 → 0.5 | \+0.5 |
| 再次放下 | 0.5 → 0 | −0.5 |

不考虑折扣时，完整循环的净进度奖励为零。

但若直接使用普通进度差分且存在折扣，循环仍可能获得正回报。因此严格实现时还需考虑时间折扣、终止奖励以及 Potential-Based Shaping 的适用条件。

### 10.4 实验对照与核心结论

PHIRL 在 Lift、PickPlaceCan 等仿真操作环境中，与 AIRL、AIRL-Pref、普通 Preference Learning 和 Rank2Reward 等方法进行比较。

作者原始实验图显示：在较长时域以及示教质量较低的实验条件下，PHIRL 的收益更加明显；只对 20% 的示教轨迹进行进度标注，就能够改善奖励学习结果。

真机实验还涉及清除毛绒玩具上的小绒球，以实际清除数量衡量任务表现。

本次可以确认具体实验设置及方法排序，但未取得完整、可精确转录的逐组数值表，因此不把柱状图的视觉估读值写成正式实验结果。

最值得学习的不是某个成功率数字，而是其科研问题设计：

**用少量附加的人类反馈，消除仅从示教行为反推奖励时存在的歧义。**

---

## 十一、最新论文案例二：PreferenceFlow——冻结 π0.5，通过人类纠正改善真机动作

2026-09-29 · 西湖大学 · arXiv:2609.36872v1

**[PreferenceFlow 原论文](<https://arxiv.org/abs/2609.36872>)**

冻结 π0.5 基线

# 69.0%

138 / 200 次成功

PreferenceFlow

# 90.5%

181 / 200 次成功

这篇论文已经核对原始 PDF 第 2、6 页的架构图与实验表。其核心价值在于通过局部偏好监督改善已经经过任务微调的冻结策略。

### 11.1 人类接管数据为什么具有更高的针对性？

传统示教数据通常来自完整的人类操作轨迹。

但部署时 VLA 最需要学习的，可能不是如何重复整个正常任务，而是在即将发生局部错误时应该怎样修正。

例如 VLA 已经成功抓住 USB 插头并移动到接口附近，但最后几毫米对齐出现错误。

此时，人类可以接管机器人，完成一个很短的修正动作。

PreferenceFlow 将这一过程转换为：

$$
\boxed{
(o_t,A_t^H,A_t^R)
}
$$

其中：

- $o_t$：接管开始时的共同观测；
- $A_t^H$：人类接管期间的动作块；
- $A_t^R$：冻结策略从相同初始观测重新采样的动作块。

训练时认为：

$$
A_t^H\succ A_t^R
$$

重要的是，两个动作块具有相同的初始条件，而非来自两个完全不同的场景。

### 11.2 作者原始架构与本讲解读

PreferenceFlow · Figure 1

**冻结 π0.5 → 真机执行**

遇到局部操作失败时采集人类纠正

**人类纠正动作**

Preferred

**机器人候选动作**

Less preferred

**Preference Model**

偏好排序 + 梯度约束 + 专家动作锚定

**Preference-Guided Flow Sampling**

推理期间沿偏好梯度调整生成动作

上图是本讲根据 Figure 1 绘制的中文教学版。已核验的作者原始架构图包含真实 Franka 插接场景与人类接管设备。

[查看论文原始 Figure 1 高清图](<https://paper-assets.alphaxiv.org/paper-figures/01a0efdf-2e7c-716e-bc24-0c71c861794e/01a0f885-878c-70bc-900f-dd5e56927f77.png>)

### 11.3 偏好模型怎样训练？

对归一化动作块 $A$，定义状态条件偏好分数：

$$
F_\phi(o,A)
$$

采用前面推导的偏好损失：

$$
\boxed{
\mathcal L_{\mathrm{pref}}
=
-\mathbb E
\log\sigma
\left[
F_\phi(o,A^H)-F_\phi(o,A^R)
\right]
}
$$

这一步本身只要求模型学会排序。

但接下来，作者还需要使用：

$$
\nabla_A F_\phi(o,A)
$$

去修改 VLA 的生成过程。

这就产生了一个新的问题：

**一个排序准确的模型，其输入梯度不一定是可靠的动作修正方向。**

---

## 十二、为什么 Preference Model 的梯度可能破坏 VLA？

假设机器人原始候选动作是 $A_0$，我们希望通过梯度上升改善动作：

$$
\boxed{
A_1=A_0+\eta\nabla_AF_\phi(o,A_0)
}
$$

如果梯度很大，动作变化就可能远远超过人类示教中的合理修正范围。

例如在一个教学算例中，某个归一化动作分量的梯度为 5，步长为 0.1，那么单次更新就会改变 0.5 个归一化动作单位。

如果这个分量对应一个经过尺度归一化的末端位移，实际运动可能明显偏离原计划。

### 12.1 Gradient-Cap Loss

PreferenceFlow 使用软梯度上限约束：

$$
\boxed{
\mathcal L_{\mathrm{cap}}
=
\mathbb E
\left[
\max
\left(
0,\|\nabla_AF_\phi\|_2-g_{\max}
\right)^2
\right]
}
$$

其中 $g_{\max}$ 是归一化动作空间中的梯度阈值。

当梯度低于阈值时，没有这项惩罚；超过阈值后，损失快速增加。

这不是严格的全局 Lipschitz 保证，而是训练数据附近的软约束。

### 12.2 Zero-Gradient Loss

作者还在专家示教动作附近增加零梯度约束：

$$
\boxed{
\mathcal L_{\mathrm{zero}}
=
\mathbb E_{\mathcal D_E,\epsilon}
\left[
\|\nabla_AF_\phi(o,A^E+\epsilon)\|_2^2
\right]
}
$$

这项约束的工程含义十分明确：

如果 VLA 已经能够生成正常、熟练的专家式动作，辅助网络就不应该继续随意修改它。

最终训练目标：

$$
\boxed{
\mathcal L=
\mathcal L_{\mathrm{pref}}
+\lambda_c\mathcal L_{\mathrm{cap}}
+\lambda_z\mathcal L_{\mathrm{zero}}
}
$$

两项正则分别作用于人类纠正数据和专家示教附近的动作区域。

理想的偏好引导场

教学示意，不是作者实测的梯度可视化。真实高维动作空间中可能存在多个有效专家动作模式。

---

## 十三、如何从偏好分数推导 Flow Matching 引导？

这是本讲数学与现代 VLA 最直接的结合。

### 13.1 从 KL 正则化策略优化出发

设原始冻结策略为：

$$
\pi_0(A|o)
$$

我们希望新策略具有更高偏好分数，但又不要与原始策略相差太大：

$$
\boxed{
J(\pi)=
\mathbb E_{A\sim\pi}[F_\phi(o,A)]
-
\beta D_{\mathrm{KL}}(\pi\|\pi_0)
}
$$

其中 $\beta>0$ 控制允许偏离基础策略的程度。

通过对概率密度构造带归一化约束的变分优化，可以得到：

$$
\boxed{
\pi^*(A|o)=
\frac{
\pi_0(A|o)
\exp(F_\phi(o,A)/\beta)
}{
Z_\phi(o)
}
}
$$

直观上，原本就有一定生成概率、同时偏好分数更高的动作，将获得更大的相对概率。

这是一种指数倾斜（Exponential Tilting）。

但是，知道目标分布长什么样，不代表已经知道应该怎样构造精确的 Flow Matching 速度场。

### 13.2 实际 Flow Guidance

定义 Flow 时间 $u\in[0,1]$，与真实机器人控制时间 $t$ 区分。

原始 Flow Policy：

$$
\frac{dA_u}{du}
=
v_\theta(o,A_u,u)
$$

先估计最终干净动作：

$$
\boxed{
\hat A_1=
A_u+(1-u)v_\theta(o,A_u,u)
}
$$

随后在估计的干净动作上计算偏好梯度：

$$
g_u=
\nabla_{\hat A_1}
F_\phi(o,\hat A_1)
$$

使用引导后的 Euler 更新：

$$
\boxed{
A_{u+\Delta u}
=
A_u+\Delta u
\left[
v_\theta(o,A_u,u)
+\lambda_g g_u
\right]
}
$$

PreferenceFlow 继承了 Q-Guided Flow 的实际采样更新，将价值梯度替换为人类偏好梯度。该更新是实用近似，不保证精确采样前面推导的 KL 最优分布。

### 13.3 具体数值算例

考虑一个动作分量：

$$
A_u=0.20
$$

基础速度场：

$$
v_\theta=0.40
$$

偏好梯度：

$$
g_u=-0.30
$$

引导权重：

$$
\lambda_g=0.5
$$

积分步长：

$$
\Delta u=0.1
$$

则基础 Flow 更新为：

$$
A_{u+\Delta u}^{\mathrm{base}}
=
0.20+0.1(0.40)=0.24
$$

加入偏好引导后：

$$
A_{u+\Delta u}^{\mathrm{guided}}
=
0.20+0.1(0.40-0.15)=0.225
$$

这相当于对基础生成方向进行了局部修正，而不是完全替换原有动作生成过程。

### 交互实验：偏好梯度怎样修改 Flow 方向？

引导权重 λ

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0 to 3
>
> **Step:** 0.05

偏好梯度

> **Slider**
>
> Current value unavailable.
>
> **Range:** -1 to 1
>
> **Step:** 0.05

原始更新结果

# 0.240

引导后更新结果

当引导权重过大时，辅助梯度甚至可能反转基础速度场的方向。这解释了为什么梯度约束十分重要。

---

## 十四、PreferenceFlow 实验：到底比哪些 Baseline 更好？

论文在单台 Franka 机器人上完成四项精密插接任务。每项任务先使用 50 条专家示教微调 π0.5，再冻结所得 checkpoint 用于偏好引导研究。

控制频率为 30 Hz，每种方法在每个任务上进行 50 次真机测试。

四项真机插接任务平均成功率



| method | 平均成功率 |
| --- | --- |
| π0.5 | 69% |
| QGF | 76% |
| FlowDAgger | 78.5% |
| Intervention BC | 84.5% |
| PreferenceFlow | 90.5% |



来源：PreferenceFlow Table I，原论文第 6 页。每种方法共 200 次测试。

| 方法 | Ethernet | USB | SATA | Charger | 平均 |
|--------|--------|--------|--------|--------|--------|
| 冻结 π0.5 | 66% | 70% | 68% | 72% | 69.0% |
| Intervention BC | 82% | 84% | 88% | 84% | 84.5% |
| QGF | 74% | 74% | 80% | 76% | 76.0% |
| FlowDAgger | 78% | 80% | 76% | 80% | 78.5% |
| PreferenceFlow | **90%** | **92%** | **92%** | **88%** | **90.5%** |

依据作者原始 Table I 核对。

这里真正值得重视的对照是 Intervention BC，而不仅仅是原始 π0.5。

因为 Intervention BC 同样能够使用人类纠正数据，PreferenceFlow 相比这一较强对照仍提高 6 个百分点，同时保持基础策略冻结。

不过，不同方法利用的监督信号并不完全相同。例如论文中的 QGF 主要使用二元轨迹结果，FlowDAgger 与 PreferenceFlow 对短接管片段的利用方式也不同，因此不能将全部差距归因于偏好损失这一项因素。

### 14.1 梯度约束消融

| 方法 | 固定引导权重 | 调低引导权重后 |
|--------|--------|--------|
| 完整 PreferenceFlow | **90.5%** | **90.5%** |
| 无 Gradient-Cap | 15.0% | 81.0% |
| 无 Zero-Gradient | 5.0% | 74.5% |
| 只有偏好损失 | 无法稳定部署 | 69.0% |

来源：论文 Table II。移除 Zero-Gradient 的同时也移除了对应专家锚定监督，因此需要将两者共同考虑。

这是整篇论文中很有价值的一组实验。

它说明偏好模型不只是一个分类器。如果最终要使用输入梯度修改高维机器人动作，那么梯度性质本身就是一个需要单独研究和验证的问题。

### 14.2 人类接管数据量与成功率


| 每任务接管 Episode 数 | 四任务平均成功率 |
| --- | --- |
| 0 | 69% |
| 10 | 78.5% |
| 20 | 83.5% |
| 30 | 87% |
| 40 | 89% |
| 50 | 90.5% |



来源：论文 Figure 4。零接管 Episode 对应原始冻结策略。

这条曲线体现了边际收益逐渐递减的现象。在所测试的任务中，早期少量针对失败状态的人工接管已经能够提供较明显的收益。

但是否普遍比收集更多完整示教更划算，还需要在相同人类操作时间与相同采集成本下进行比较。

### 14.3 一个不应该忽视的负面结果

论文另外比较了直接候选排序和梯度引导：

依据论文 Table IV 与 Table I 重绘。五候选排序获得了更高的观察成功率，但需要生成五个完整动作样本；其实际端到端延迟与梯度引导方法仍需实测比较。

这意味着 PreferenceFlow 的核心价值至少有两个可能来源：

第一，人类偏好监督本身非常有用。

第二，如何使用已经学会的偏好模型——直接排序还是修改生成速度场——仍然存在研究空间。

对于科研实验，这种对照比只报告主方法领先冻结基线更具有启发性。

---

## 十五、工程实践：如何把人类偏好学习接入双臂 VLA？

结合此前已经完成的双臂遥操作与 LeRobot 数据采集经验，可以先构建一个独立的 Action Preference Model，而不立即修改基础 VLA。

### 15.1 数据应该怎样存储？

```python
sample = {
    "episode_index": episode_id,
    "start_frame_index": frame_id,

    "observation": {
        "image": scene_image,
        "left_wrist_image": left_image,
        "right_wrist_image": right_image,
        "state": robot_state,
    },

    "task": instruction,

    "human_action_chunk": human_actions,
    "robot_action_chunk": robot_actions,

    "preference": 1,
    "intervention_reason": reason,
}
```

与原本的 LeRobot 示教数据相比，这里最重要的新增内容不是更多普通动作，而是同一初始状态下的行为比较。

`intervention_reason` 可以进一步区分：

- 视觉定位偏差；
- 插入姿态错误；
- 双臂协同冲突；
- 非预期接触；
- 动作过快；
- 当前任务阶段判断错误。

这些标签对于未来分析模型到底学习了什么非常重要。

### 15.2 最小 PyTorch 偏好学习实现

```python
import torch
import torch.nn.functional as F

# obs_embedding: [B, D]
# human_actions: [B, H, action_dim]
# robot_actions: [B, H, action_dim]

score_h = preference_model(
    obs_embedding,
    human_actions
).reshape(-1)

score_r = preference_model(
    obs_embedding,
    robot_actions
).reshape(-1)

loss_pref = -F.logsigmoid(
    score_h - score_r
).mean()

optimizer.zero_grad()
loss_pref.backward()
optimizer.step()
```

这里的输出是相对偏好分数，不是已经经过校准的成功概率，也不是 Bellman Q 值。

### 15.3 进一步增加输入梯度约束

```python
def action_gradient(model, obs, actions):
    actions = actions.detach().requires_grad_(True)

    scores = model(obs, actions)

    grad = torch.autograd.grad(
        outputs=scores.sum(),
        inputs=actions,
        create_graph=True,
    )[0]

    return grad.flatten(start_dim=1)

grad_h = action_gradient(
    preference_model,
    obs_embedding,
    human_actions,
)

grad_r = action_gradient(
    preference_model,
    obs_embedding,
    robot_actions,
)

loss_cap = 0.5 * (
    F.relu(grad_h.norm(dim=1) - g_max).square().mean()
    + F.relu(grad_r.norm(dim=1) - g_max).square().mean()
)

grad_demo = action_gradient(
    preference_model,
    demo_obs_embedding,
    demo_actions + demo_noise,
)

loss_zero = grad_demo.square().sum(dim=1).mean()

loss = (
    loss_pref
    + lambda_cap * loss_cap
    + lambda_zero * loss_zero
)
```

这只是训练核心逻辑。实际需要处理归一化、不同数据 Batch、冻结编码器、混合精度、二阶梯度显存开销及数据划分。

对于两条六自由度机械臂，若每只夹爪另有一个控制维度，则教学示例中的动作张量可以为：

```text
[B, H, 14]
```

其中 12 维对应机械臂关节，2 维对应夹爪；实际仍应以数据集的动作定义为准。

---

## 十六、与你已有世界模型研究的联系：预测正确与行为正确是两回事

这一点对于 VLA、WAM、JEPA 尤其重要。

假设一个世界模型可以预测：

$$
\hat z_{t+1}
=
f_\theta(z_t,a_t)
$$

即便模型非常准确，也不意味着动作具有很高任务价值。

例如：

| 行为 | 世界模型预测 | 实际执行 | 预测误差 | 任务评价 |
|--------|--------|--------|--------|--------|
| 正常插入 | 成功插入 | 成功插入 | 小 | 好 |
| 错误推进 | 插头被卡住 | 插头被卡住 | 小 | 差 |
| 意外恢复 | 插接失败 | 成功恢复 | 大 | 可能好 |

因此：

$$
\boxed{
\text{Prediction Consistency}
\neq
\text{Task Desirability}
}
$$

这正是预测验证器与奖励评价器应当区分的原因。

对于已有的 PGWM 类动作块验证系统，可以考虑让两个模块承担不同职责。

世界模型验证与人类偏好评价的互补关系

**VLA / WAM 生成候选动作**

**World Model**

预测执行后会发生什么

$\hat z_{t+k}$

**Preference Model**

评价这种行为是否合理

$F_\phi(o,A)$

**候选筛选与执行**

保留独立物理安全约束

**真实反馈 · 预测验证 · 必要时重规划**

研究性组合架构，尚不是经过实验验证的现成算法。

一种可研究的候选动作评价形式是：

$$
\boxed{
S(A)=
F_\phi(o,A)
-\lambda_u U_\theta(o,A)
-\lambda_c C_{\mathrm{physics}}(o,A)
}
$$

其中 $U_\theta$ 是执行前估计的预测不确定性，$C_{\mathrm{physics}}$ 是物理违规代价。

必须注意，执行前的预测不确定性与执行后的预测残差不同。后者不能在尚未执行动作时直接获得，除非使用经过验证的残差预测模型。

这种分工比把所有异常都简单归结为 latent prediction error 更具有解释力。

---

## 十七、科研实验设计：如何证明学会的是操作偏好，而不是人类动作风格？

建议首先固定同一个 VLA checkpoint 和原始示教数据，围绕人工接管学习展开研究。

| 实验组 | 方法 | 验证目标 |
|--------|--------|--------|
| A | Frozen VLA | 原始能力 |
| B | Intervention BC | 直接学习纠正动作的效果 |
| C | Binary Reward Critic | 二元结果监督基线 |
| D | Preference Reranking | 偏好模型本身的价值 |
| E | Preference Gradient Guidance | 梯度引导的独立收益 |
| F | E + Gradient Regularization | 梯度稳定性 |
| G | F + World Model Verification | 预测验证与偏好引导是否互补 |

### 17.1 最值得做的实验一：同样的人类接管时间

不要只比较 50 条接管 Episode 与 50 条完整示教，因为两者需要的人类时间可能完全不同。

应至少同时报告：

$$
T_{\mathrm{human}}
=
\sum_iT_{\mathrm{intervention},i}
$$

即实际人工操作时间，以及总机器人运行时间、数据处理时间和训练成本。

真正有意义的问题是：

在相同的人工标注与接管成本下，哪种方法能够带来更大的性能改善？

### 17.2 实验二：局部纠错是否真的由偏好驱动？

可以使用相同仿真快照，分别测试：

人类修正、原始 VLA 动作、随机修正、偏好引导动作。

比较：

- 动作排序准确率；
- 插入对齐误差；
- 横向接触力；
- 修正后的任务成功率；
- 无需纠正状态中的错误修改率。

尤其应该记录模型在正常状态下是否会过度干预。

### 17.3 实验三：成功率与计算开销

同一个 Preference Model 可以用于不同的部署方式。

| 方式 | 计算特点 |
|--------|--------|
| 直接排序 | 生成多个动作块，再分别打分 |
| 梯度引导 | 生成过程中反复计算输入梯度 |
| 单次残差修正 | 仅对已有候选执行一次或少量调整 |

不能简单用模型调用次数代替端到端延迟。

GPU 并行采样可能使五个候选的墙时成本没有增加五倍，而梯度计算也可能引入较大的显存和反向传播开销。

需要实测：

$$
T_{\mathrm{total}}
=
T_{\mathrm{encoding}}
+
T_{\mathrm{sampling}}
+
T_{\mathrm{preference}}
+
T_{\mathrm{communication}}
$$

并报告 P50、P95 延迟以及实际控制频率。

---

## 十八、一个重要的长时序问题：局部偏好不一定等于长期价值

假设机器人需要完成：

“打开盒子 → 放入零件 → 关盖。”

当前两个动作分别是：

- A：立即关盖。
- B：继续保持盒盖打开。

如果偏好模型只根据当前画面评价盒子是否整齐，它可能偏好 A。

但整个任务尚未完成放入零件的步骤，因此 A 会阻碍长期任务成功。

这说明：

$$
\boxed{
F_\phi(o_t,A_t)
\neq
Q^\pi(o_t,A_t)
}
$$

前者可以表示局部动作偏好，后者应包含未来长期任务回报。

一种可能的研究方案是引入任务阶段和历史记忆：

$$
F_\phi(o_t,m_t,A_t)
$$

其中 $m_t$ 保存已完成的子目标、历史操作结果和当前任务阶段。

结合第 038 讲的 Options、第 039 讲的时序规范、第 045 讲的 Successor Features，可以构建多层评价机制：

| 评价层级 | 主要判断 |
|--------|--------|
| 局部动作偏好 | 当前动作是否合理 |
| 技能完成度 | 当前子任务是否取得进展 |
| 长期价值 | 当前选择是否有利于最终任务 |
| 时序规范 | 是否符合任务顺序及硬约束 |

对于当前长时序具身研究，这种层级划分可能比单纯扩大 Reward Model 参数量更加重要。

---

## 十九、常见误区与工程 Debug

| 常见误区 | 正确理解 |
|--------|--------|
| IRL 能唯一恢复真实人类奖励 | 奖励存在不可辨识性 |
| GAIL 与 BC 完全相同 | 两者匹配的对象与训练过程不同 |
| Preference Score 就是 Q 值 | 偏好分数未必具有长期回报语义 |
| 人类接管动作一定更优 | 操作者也可能犯错，两个动作的后续观测条件可能不同 |
| 排序准确就能用于梯度引导 | 输入梯度需要单独验证与约束 |
| 冻结 VLA 就不会破坏原能力 | 过强的推理引导仍可能严重改变执行行为 |
| 任务进度单调增加就一定正确 | 某些恢复动作需要暂时后退或重新抓取 |
| 人类偏好可以代替安全控制 | 软评价不能代替硬件保护与物理约束 |

工程中如果发现加入 Preference Model 后，机器人动作明显抖动，应优先检查动作归一化、偏好梯度范数、引导权重、Flow 时间方向以及专家动作附近的非必要修改，而不是立刻怀疑基础 VLA 的训练结果。

---

## 二十、课后思考题

**第 1 题：偏好概率计算**

两个机器人候选动作的评价分数分别为：

$$
F(A)=1,\qquad F(B)=3
$$

根据 Bradley–Terry 模型，B 优于 A 的预测概率约为多少？

50%

73.1%

88.1%

95.3%

---

**第 2 题：预测准确性与任务价值**

世界模型准确预测了插头接下来会被卡住，而真实执行也确实卡住了。预测残差几乎为零。

此时能否仅凭残差判断动作质量很好？

可以，因为模型预测非常准确

不可以，因为预测一致性不等于任务价值

**第 3 题：科研开放题**

假设你已有一个冻结的 π0.5 和 50 条人类纠正轨迹，希望训练一个可以同时服务 VLA 和 WAM 的任务评价模型。

请设计其数据结构、偏好训练损失、梯度正则化方式、候选排序机制及公平对照实验。进一步思考，如何验证评价模型在不同任务阶段都能够识别有效的失败恢复动作，而不会把短期任务进度下降错误地视为坏行为？

---

## 二十一、参考文献与推荐阅读顺序

| 文献 | 阅读价值 |
|--------|--------|
| Ng &amp; Russell, ICML 2000. [Algorithms for Inverse Reinforcement Learning](<https://ai.stanford.edu/~ang/papers/icml00-irl.pdf>) | 奖励反演与不可辨识性 |
| Abbeel &amp; Ng, ICML 2004. [Apprenticeship Learning via Inverse Reinforcement Learning](<https://doi.org/10.1145/1015330.1015430>) | 特征匹配和专家性能保证 |
| Ziebart et al., AAAI 2008. [Maximum Entropy Inverse Reinforcement Learning](<https://www.cs.cmu.edu/~bziebart/publications/maximum-entropy-inverse-reinforcement-learning.html>) | 最大熵 IRL 数学基础 |
| Ho &amp; Ermon, NeurIPS 2016. [Generative Adversarial Imitation Learning](<https://arxiv.org/abs/1606.03476>) | 对抗式模仿学习 |
| Christiano et al., NeurIPS 2017. [Deep Reinforcement Learning from Human Preferences](<https://arxiv.org/abs/1706.03741>) | 人类偏好奖励学习 |
| Fu et al., ICLR 2018. [Learning Robust Rewards with Adversarial Inverse Reinforcement Learning](<https://arxiv.org/abs/1710.11248>) | AIRL 与奖励迁移 |
| Yu et al., 2026-09-25. [PHIRL](<https://arxiv.org/abs/2609.31855>) | 人类进度反馈与奖励漏洞 |
| Tang et al., 2026-09-29. [PreferenceFlow](<https://arxiv.org/abs/2609.36872>) | 冻结生成策略的偏好引导 |

人物与实验室资料：[Ziebart 的 CMU 学术主页](<https://www.cs.cmu.edu/~bziebart/>)、[Abbeel 的 Berkeley 官方主页](<https://www2.eecs.berkeley.edu/Faculty/Homepages/abbeel.html>)、[Tufts AABL Lab](<https://aabl.cs.tufts.edu/people.html>)、[西湖大学 MiLAB](<https://milab.westlake.edu.cn/>)。

建议优先精读 PreferenceFlow 的 Method、Table II 和 Table IV，特别关注其梯度正则、候选排序与随机偏好标签对照。这些实验能够帮助理解一篇具身智能论文怎样证明辅助评价模型的有效性，而不仅仅是证明添加新模块后成功率提高了。

---

**一句话总结：** 逆强化学习试图从人类行为中反推任务目标，最大熵原理为多样化、非完全最优的专家行为建立概率解释，而现代偏好学习进一步利用人类局部纠正训练动作评价模型，使机器人能够在不重新训练基础 VLA 的情况下改善生成与执行行为。
