# 第038讲｜层次强化学习与时间抽象：从 Options、SMDP 到长时序 VLA 的技能调度

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 20 日

难度 ★★★★★  建议学习 25–30 分钟  前置：Bellman、Actor-Critic、Action Chunking、VLA、Memory

上一讲研究 Offline-to-Online RL，解释机器人如何使用示教和在线经验继续改进 VLA。今天解决下一层问题：

**即使每个动作块都能执行正确，机器人如何把数百甚至数千个控制动作组织成一个完整的长时序任务？**

例如双臂机器人执行“把桌上的工具放入盒子，并关上盒盖”。低层 VLA 可以生成抓取、搬运、松开等连续动作，但整个任务还需要决定先抓什么、什么时候完成当前技能、失败后是否重试，以及何时切换到下一技能。

本讲重点不是再训练一个更强的动作生成器，而是理解**时间抽象（Temporal Abstraction）如何把连续控制变成可以组合、可以终止、可以重规划的技能**。

本期重点分析两篇经过检索核实的近期研究：


*原对话图组待补。*


**[Q-Shaped Options for Hierarchical Reinforcement Learning](<https://arxiv.org/abs/2610.12135>)**

2026-10-08 · Clarisse Wibault、Jakob Foerster 等

研究如何学习一种既保留控制信息、又能合并等价行为的技能表示。

---


*原对话图组待补。*


**[What Matters in Orchestrating Robot Policies: A Systematic Study of Hierarchical VLA Agents](<https://arxiv.org/abs/2606.10267>)**

2026-09-06 · v2 · Google DeepMind

将 VLM 规划、VLA 执行、技能终止和 Memory 统一到层次控制框架中，系统测试哪些设计真正有效。

---

## 一、理论起源：从 Feudal RL 到 Options，谁建立了层次强化学习？

层次强化学习（Hierarchical Reinforcement Learning，HRL）并不是大语言模型出现后才产生的思路。

早期人工智能就面临一个问题：智能体不能永远只在最底层选择动作，也需要选择一整段具有意义的行为。

### 1.1 四个关键发展节点

1. **1993 年：Peter Dayan 与 Geoffrey Hinton — Feudal Reinforcement Learning**
   
   提出管理者—执行者式层次强化学习。高层下达子目标，低层学习如何完成，不同层次在不同时间和空间尺度上工作。其原始实验主要是迷宫，而不是现代机器人 VLA。
2. **1999 年：Richard Sutton、Doina Precup 与 Satinder Singh — Options Framework**
   
   在 *Between MDPs and Semi-MDPs* 中系统形式化了时间延展动作，并证明给 MDP 加入 Options 后可以形成半马尔可夫决策过程（SMDP）。这是本讲最重要的数学基础。
3. **2000 年前后：Thomas Dietterich — MAXQ**
   
   研究如何把原始 MDP 分解成一系列子任务，并相应分解价值函数。重点从“已有技能如何调用”扩展到“子任务的价值如何组合”。
4. **2017 年：Pierre-Luc Bacon、Jean Harb 与 Doina Precup — Option-Critic**
   
   提出端到端学习 Option 内部策略和终止条件的框架，不必预先手工规定全部技能内部控制器。这使 Options 从设计好的宏动作进一步发展为可以学习的技能。

### 1.2 人物关系网：可确认的师承与合作

经典 HRL 的学术谱系

![原讲义教学示意图 1](assets/038/diagram-1.svg)

根据研究者公开履历与大学资料整理。Bacon 于 2018 年在 McGill 取得博士学位，导师为 Precup；Sutton 与 Precup 的博士师承及 Options 合作亦有公开记录。

还有一个与今天最新论文有关的人物：

Jiaheng Hu 在个人主页明确写明，其 UT Austin 博士研究由 Peter Stone 和 Roberto Martín-Martín 共同指导，曾在 Google DeepMind 实习。

本讲 Hi-VLA 研究由 Hu、Mohit Shridhar、Dhruv Shah、Jie Tan、Annie Xie 等人共同完成，论文列出的机构是 Google DeepMind。这是可核实的项目合作与个人科研经历，但不意味着所有共同作者属于相同的导师—学生谱系。

从方法学上看，经典 Options 学派研究怎样定义、学习和组合时间延展动作；DeepMind 的 Hi-VLA 则把这一思想应用于 VLM 调度 VLA 的工程系统。它们具有清晰的理论继承关系，但不是同一个实验室连续开发的同一算法。

---

## 二、先从工程问题出发：一个长时序任务有多少层控制？

假设一台双臂机器人需要完成：

“抓起桌上的红色物体，放入盒中，盖好盒盖。”

通常至少涉及三个时间尺度。

长时序机器人控制的三层结构

**高层任务规划 · 秒到数十秒**

抓取红色物体 → 放入盒中 → 盖好盒盖

**VLA · 多次 Action Chunk 推理**

腕部图像 + 关节状态 + 当前子目标 → 预测短动作段

**底层控制 · 20–100 Hz 或更高**

关节位置、末端速度、夹爪指令、控制反馈

教学设计的层次结构。时间尺度是说明性示例，并非某篇论文要求的标准频率。VLA 规划与底层伺服也可能分布在不同控制进程。

这里存在一个容易混淆的概念：

**Action Chunk 不等于 Option。**

Action Chunk 通常是一段低层控制命令；Option 则是具有内部策略和终止机制的时间延展技能。

例如一个“抓取杯子”的 Option 可能持续 3 秒，中途调用 6 次 VLA，生成 6 个不同的 Action Chunk。只要抓取尚未完成，当前 Option 便可以继续执行，并通过最新观测修正动作。

这就是长时序控制需要时间抽象的原因。

---

## 三、核心理论一：Option 到底由什么组成？

Sutton、Precup 和 Singh 将 Option 定义为三个组成部分：

$$
\boxed{
\omega=(\mathcal I_\omega,\pi_\omega,\beta_\omega)
}
$$

分别为启动集合、内部策略和终止函数。

| 数学符号 | 理论含义 | 双臂机器人中的实际实现 |
|--------|--------|--------|
| $\mathcal I_\omega$ | 哪些状态允许启动技能 | 目标可见、机械臂可达、夹爪未占用 |
| $\pi_\omega(a\mid s)$ | 技能执行过程中怎样选动作 | 以当前子目标为条件的 VLA 或控制器 |
| $\beta_\omega(s)$ | 到达某状态后终止的概率 | 根据物体位姿、抓取状态与超时判断 |

### 3.1 启动条件在机器人上怎样实现？

以“抓取杯子” Option 为例，可以设：

$$
\mathcal I_{\mathrm{grasp}}
=
\left\{
s:
\begin{array}{l}
\mathrm{visible}(cup)=1,\\
\mathrm{reachable}(cup)=1,\\
\mathrm{gripper\_free}=1
\end{array}
\right\}
$$

这不是复杂的数学装饰。

实际工程中，这三个条件分别对应目标检测、机械臂 IK 可达性判断以及夹爪反馈。

如果不检查启动条件，高层规划器可能在物体不可达时反复要求 VLA 抓取，使机器人产生无效动作甚至危险运动。

### 3.2 内部策略可以直接使用 VLA

给定当前 Option 的语言子目标 $g_\omega$：

$$
\boxed{
A_t=
\pi_{\mathrm{VLA}}(o_t,q_t,g_\omega)
}
$$

这里 $A_t$ 是短动作块，$o_t$ 为相机观测，$q_t$ 是关节或本体状态。

在代码中，Option 并不必然对应一个单独训练的神经网络。完全可以使用同一个冻结 VLA，通过不同语言指令执行不同技能。

例如：

- `grasp the red object`
- `place the object into the box`
- `close the lid`

这是一种无需先修改 VLA 主干的工程实现方式。

### 3.3 终止条件不应等同于固定步数

一个简单的终止函数是：

$$
\beta_\omega(s)=
\begin{cases}
1,&\text{目标完成}\\
0,&\text{否则}
\end{cases}
$$

但抓取完成不能仅凭“夹爪已经闭合”判断。

更合理的检查可能包括：

$$
\boxed{
\mathrm{grasp\_success}
=
\mathrm{gripper\_closed}
\land
\mathrm{object\_moving\_with\_gripper}
}
$$

它可进一步结合图像检测、夹爪电流、触觉和末端运动一致性实现。

对于真实系统，还需要单独处理失败、超时、碰撞风险和人工急停。不能让一个成功判别器承担所有安全职责。

---

## 四、核心理论二：为什么 Options 会引出 SMDP？

普通 MDP 的动作每一步都进行决策：

$$
s_t\xrightarrow{a_t}s_{t+1}
$$

而一个 Option 可能执行 $k$ 个控制周期：

$$
s_t\xrightarrow{\omega}s_{t+k}
$$

这个 $k$ 不一定是固定常数。

假设一次抓取持续 25 步，另一次因为发生遮挡需要调整视角，持续 40 步。

两次执行的是相同的 Option，却具有不同的持续时间。

所以高层状态转移不仅需要知道下一状态，还需要知道持续时间：

$$
\boxed{
P(s',k\mid s,\omega)
}
$$

这就是 Semi-Markov Decision Process（半马尔可夫决策过程）的基本特点。

### 4.1 SMDP Bellman 方程

设每个底层周期的奖励为 $r_{t+j+1}$，底层折扣为 $\gamma$。

一个 Option 的累计奖励：

$$
\boxed{
R_t^\omega
=
\sum_{j=0}^{k-1}
\gamma^j r_{t+j+1}
}
$$

完成当前 Option 后，再选择下一个技能：

$$
\boxed{
Q(s_t,\omega)
=
\mathbb E
\left[
R_t^\omega
+
\gamma^k
\max_{\omega'}Q(s_{t+k},\omega')
\right]
}
$$

这里最容易犯错的是：

$$
\gamma^k
$$

而不是始终使用 $\gamma$。

**工程解释：** 当前技能执行得越久，下一阶段价值距离当前决策就越远。若奖励按底层时间步折扣，高层 Bootstrapping 就必须使用真实经过的步数。

这一公式适用于满足半马尔可夫条件的技能；若策略依赖历史而不仅是当前状态，需要把有效的历史记忆或 Belief State 纳入高层状态。

## 五、数值例子：一个抓取 Option 的 Q 值如何计算？

假设机器人底层控制频率：

$$
f_c=20\ \mathrm{Hz}
$$

抓取 Option 执行：

$$
k=25\ \text{步}
$$

因此实际耗时：

$$
T=\frac{25}{20}=1.25\ \mathrm{s}
$$

每步折扣为：

$$
\gamma=0.99
$$

假设前 24 个控制周期奖励为 0，第 25 步成功抓取获得阶段奖励 1。

此时：

$$
R_t^\omega=\gamma^{24}\times1\approx0.7857
$$

如果完成抓取后的高层价值：

$$
V(s_{t+25})=0.8
$$

则：

$$
Q(s_t,\omega)
=
0.7857+0.99^{25}\times0.8
$$

$$
\boxed{
Q(s_t,\omega)\approx1.408
}
$$

这个 Q 值不是成功概率，因为这里使用的是折扣阶段奖励加后续价值，可以大于 1。

如果错误地在 Bootstrapping 项使用 $\gamma$ 而非 $\gamma^{25}$，后续价值会从约 0.622 增加到 0.792，导致这一例子中的价值估计偏高约 0.170。

工程计算：Option 长度如何改变后续价值折扣？

底层控制频率  Hz

> **Slider**
>
> Current value unavailable.
>
> **Range:** 10 to 100
>
> **Step:** 10

Option 实际执行步数  步

> **Slider**
>
> Current value unavailable.
>
> **Range:** 5 to 100
>
> **Step:** 5

每步折扣因子

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0.95 to 1
>
> **Step:** 0.005

实际执行时间

# s

正确折扣 γ\^k

误用 γ 的差额

交互计算仅展示折扣差异，不等于实际训练得到的 Q 值。若奖励按物理时间而非底层离散步定义，还应采用一致的连续时间折扣或时间尺度转换。

### 5.1 Replay Buffer 应该存储什么？

如果已经在使用离线或在线 RL，可以将一条 Option Transition 记录为：

```python
transition = {
    "obs_start": obs_start,
    "option_id": option_id,
    "duration_steps": k,
    "discounted_reward": R_option,
    "obs_end": obs_end,
    "terminated": task_done,
    "termination_reason": reason,
    "policy_version": version,
}
```

随后高层 Critic 的训练目标可写为：

```python
discount = gamma_step ** duration_steps

target_q = (
    discounted_reward
    + (1.0 - task_done) * discount * next_v
)
```

注意 `terminated` 与 `termination_reason` 需要区别：一个技能正常完成，不代表整个任务已经终止。

这是 Option 级 Replay 与上一讲普通动作块 Replay 的关键区别。

---

## 六、核心理论三：技能边界如何影响长时序任务成功率？

假设一个任务需要四个子技能：

$$
\omega_1\rightarrow\omega_2\rightarrow\omega_3\rightarrow\omega_4
$$

每个技能在**实际到达该阶段的条件下**成功概率均为 0.9，那么整个任务的成功率为：

$$
\boxed{
P(\mathrm{success})=0.9^4=0.6561
}
$$

这说明，即使每个技能看起来成功率很高，长时序整体成功率也可能显著下降。

这里的乘积并不要求技能独立，但每一项必须被定义为“此前阶段均成功且进入该阶段时”的条件成功概率，而不是独立评估的任意四个边际成功率。

### 6.1 为什么技能交接状态比单个技能成功更重要？

考虑“抓取物体 → 插入插孔”。

第一阶段抓取成功，并不意味着物体姿态适合第二阶段。

如果机器人夹住了物体，但工具轴线倾斜 20°，那么抓取技能的二元成功检测可能返回 1，而插入技能的难度却非常高。

因此高层不只需要：

$$
\mathrm{success}(\omega_i)
$$

还应关注技能终止状态对下一个技能的影响：

$$
\boxed{
V_{\mathrm{handoff}}(s_{t+k},\omega_{i+1})
}
$$

这个价值衡量当前交接状态是否有利于后续技能执行。

它可以由后续继续执行的真实成功率、一个已校准的 Critic 或经过验证的世界模型近似估计。

**实际意义：** 抓取不应只要求“没有掉落”，而应尽量让目标以适于插入的姿态结束。

这也是层次强化学习与前面几讲局部信用分配、物理状态估计和在线 RL 之间最有价值的联系。

---

## 七、最新论文案例一：Q-Shaped Options（QSO）

2026 年 10 月 8 日 · Clarisse Wibault、Antoine Gorceix、Jakob Foerster 等

**[Q-Shaped Options for Hierarchical Reinforcement Learning](<https://arxiv.org/abs/2610.12135>)**

这篇论文研究的问题比“把任务分成几段”更深：

**应该怎样表示一个技能，使得不同状态中具有相同控制意义的行为能够共享数据，同时不丢失决定正确动作所必需的信息？**

### 7.1 为什么不能直接把目标状态作为 Option？

假设机器人在桌面不同位置抓取相同杯子。

两次抓取的绝对关节位置、末端坐标和相机图像都不同，但它们可能代表相同的相对运动意图：

“相对杯柄向右移动 5 cm 并闭合夹爪。”

如果高层 Option 直接使用绝对目标状态，许多本质上相同的行为会被当成不同技能，使数据难以共享。

然而如果过度压缩，又可能把“向左移动”和“向右移动”编码成同一个技能，令低层控制器无法知道实际该怎么运动。

QSO 正是尝试在两者之间取得平衡。

### 7.2 QSO 的三个设计目标

论文明确提出：

- 表示动作段达到的结果，而不是完整复制执行轨迹。
- 保留低层最优控制所需要的行为差异。
- 合并与控制决策无关的冗余行为差异。

因此学习一种 Option Encoder：

$$
\boxed{
\omega_t=\phi_\psi(s_t,s_{t+k})
}
$$

它同时使用起始状态和经过 $k$ 步后达到的状态，表达相对变化。

注意这不是说直接用位移向量就足够了。实际的 $\phi_\psi$ 是经过训练的表征网络，需要学习哪些状态变化具有相同控制含义。

### 7.3 两层 Q 函数如何塑造 Option 表征？

QSO 同时使用：

$$
Q_l(s,\omega,a)
$$

和：

$$
Q_h(s,g,\omega)
$$

前者属于低层控制器：在当前 Option 下，哪个具体动作更好？

后者属于高层：对于最终目标 $g$，当前选择哪个 Option 更好？

论文联合优化与这两层 Q 函数相关的损失，使共享编码器 $\phi_\psi$ 同时受到两类价值约束。

QSO 的 Option 表征学习机制

**起始状态 $s_t$ \+ 达成状态 $s_{t+k}$**

**Option Encoder $\phi_\psi$**

压缩相对行为结果

**Low-Level Q**

保留动作选择需要的信息

**High-Level Q**

减少无意义的技能区别

根据 QSO 第 4 节方法绘制的教学结构图，不是论文原始架构图。作者公开实现：[QSO GitHub](<https://github.com/CWibault/QSO>)。

### 7.4 什么叫 Control-Sufficient Action Abstraction？

设在当前状态 $s$，两个目标状态为 $g_1,g_2$。

如果编码器将它们映射为相同 Option：

$$
\phi(s,g_1)=\phi(s,g_2)
$$

那么一个控制充分的抽象至少应保证它们需要的最优动作集合一致：

$$
\boxed{
\arg\max_a Q^*(s,g_1,a)
=
\arg\max_a Q^*(s,g_2,a)
}
$$

否则低层策略接收到同一个 Option，却需要选择两套不同动作，不可能同时正确执行。

这就是 QSO 引入低层 Q 函数约束的理论动机。

需要强调，论文证明的是在精确 Q 表示等假设下的控制充分性结果，并不是说训练完成的神经网络一定严格满足这一性质。

### 7.5 QSO 实验结果：并非所有任务都领先

论文在 OGBench 的离线目标条件任务上评测，使用 1M 训练步、4 个随机种子，并给出 Bootstrap 置信区间。

| 任务 | QSO | 代表性最强对照 |
|--------|--------|--------|
| humanoidmaze-giant-stitch | **90%** | OPAL 82% |
| antmaze-giant-stitch | 68% | DSHARSA 72% |
| cube-double-play | 70% | DSHARSA 80% |
| cube-triple-play | 22% | QC 23% |

来源：QSO Table 2。数值为各环境中五个评测目标的平均成功率；这里同时展示 QSO 的优势和未领先的环境，避免选择性报告。

QSO 最有价值的结果不只是某个 Benchmark 分数，而是表征消融。

在 `cube-double-play` 上：

- 完整 QSO：70%。
- 仅高层 Q 塑造 Option：47%。
- 仅低层 Q 塑造 Option：70%。

在 `antmaze-giant-stitch` 上，完整方法为 68%，只保留低层塑造则下降至 38%。

这说明两种 Q 函数的作用具有任务依赖性：有些任务更需要保留精细控制差异，有些任务更依赖高层行为抽象。

### 7.6 一个容易误读的实现细节

QSO 使用固定长度的轨迹片段训练技能表示，但实际部署时，高层可以在每个时间步重新采样 Option，使意图在连续表征空间中逐渐变化。

因此，**QSO 不是简单的“选择一个 Option，然后完全固定执行 $k$ 步”系统**。

这与本讲前面介绍的经典 Call-and-Return Option 执行方式不同，应当分开理解。

而且 QSO 目前的主要验证仍是仿真离线 RL，不能直接推断它已经适用于任意真实双臂 VLA 系统。

---

## 八、最新论文案例二：Google DeepMind 系统研究了怎样调度 VLA

2026 年 9 月 6 日更新 v2 · Jiaheng Hu、Mohit Shridhar、Caden Lu 等

**[What Matters in Orchestrating Robot Policies: A Systematic Study of Hierarchical VLA Agents](<https://arxiv.org/abs/2606.10267>)**

这篇论文更偏向系统工程，尤其适合具身智能研究者。

作者使用 Options 风格的统一框架，研究以下设计：高层 VLM 如何规划，低层 VLA 如何执行，什么时候切换技能，怎样给 VLM 提供观测和 Memory。

### 8.1 作者原始真机实验图

## Hi\-VLA · 原始 ALOHA 真机实验图

App source (HTML and JavaScript)

![Google DeepMind Hi-VLA official real ALOHA robot experiment, two robot arms manipulating grapes and banana into matching colored trays](<https://jiahenghu.github.io/hi-vla/assets/figures/real-robot-fruit.png>)

来源：Hu et al., 2026，[作者官方项目页](<https://jiahenghu.github.io/hi-vla/>) 的 Real Robot Experiment 原始图。双臂 ALOHA 按水果颜色进行归类，图像属于真实实验现场。

### 8.2 最重要的结果：不是所有层次系统都有效

作者比较 Flat VLA、Naive Hierarchy 和经过系统设计的 Best Hierarchy。

三类系统在长时序任务上的成功率



| method | 成功率 |
| --- | --- |
| Flat VLA | 25.3% |
| Naive Hierarchy | 40.56% |
| Best Hierarchy | 67.08% |



依据作者官方项目页 Key Results 重绘，属于其长时序任务评测协议。三个配置使用相同底层 VLA，以比较不同调度设计的系统收益。

最优层次配置相较 Flat VLA：

$$
67.08-25.30=41.78\ \text{pp}
$$

相较 Naive Hierarchy：

$$
67.08-40.56=26.52\ \text{pp}
$$

这说明仅仅增加一个高层 VLM 并不能确保性能很好。**高层与低层怎样交换任务、观察进度和及时纠错，同样重要。**

### 8.3 真机成功次数

作者在真实 ALOHA 水果分类任务中报告：

| 系统 | 正确放置水果数 |
|--------|--------|
| Flat VLA | 3/15 |
| Naive Hierarchy | 9/15 |
| Best Hierarchy | **12/15** |

作者展示的失败案例包括将红葡萄错误放置后的恢复能力。Naive Hierarchy 能完成部分动作，但不具备同样有效的纠错机制。

这里的 12/15 是水果正确放置数量，不应直接描述为 15 个独立 Episode 中成功 12 次。

### 8.4 哪些系统设计最值得注意？

作者官网给出了几组重要消融：

| 设计维度 | 长时序任务中的相对变化 |
|--------|--------|
| 以成功检测终止代替固定时域 | \+5.0 pp |
| 终止由 VLM 判断 | −8.9 pp |
| 给观测加入 Contact 信息 | \+13.5 pp |
| 使用跨 Episode Reflection | \+7.6 pp |
| 将 Memory 原样扩展为完整历史 | −0.9 pp |

来自各自独立消融的长时序结果，以每组对应基线为参考，不能把这些增益直接相加。

这些结论非常有工程指导价值。

**第一，技能什么时候结束，往往比高层规划器有多大更重要。** 过早切换会让动作未完成；过晚切换则浪费时间，甚至破坏已完成的物理状态。

**第二，低层控制器必须能理解并服从子目标。** 高层规划再正确，如果低层无法执行相应语言指令，整个层次结构仍然无效。

**第三，Memory 不是越长越好。** 原样增加历史信息，在这组消融中没有带来收益；跨 Episode 的经验反思反而更有帮助。

这与前面的 Memory 理论形成联系：机器人需要保存可供决策使用的历史信息，而不是简单无限追加图像和文本。

---

## 九、工程实现：如何在一个冻结 VLA 上搭建最小 Hi-VLA？

以双臂操作为例，不需要一开始就训练复杂的 Option-Critic。

可以先使用三个模块：

**High-Level Planner**

输入当前任务进度、场景摘要和历史失败原因，生成下一条语言子目标。

---

**Low-Level VLA**

使用图像、本体状态和语言子目标生成 Action Chunk，并在技能执行期间持续闭环更新。

---

**Termination / Verification**

由物体状态、夹爪反馈、视觉检测等判断子目标是否完成；单独检测失败、超时及安全事件。

### 9.1 控制循环伪代码

```python
task = "将红色物体放入盒中并关盖"
option = None
memory = []

while not task_finished:
    obs = read_cameras_and_robot_state()

    if option is None:
        option = planner.select_option(
            task=task,
            observation=obs,
            memory=memory,
        )

    # 真实执行前检查可达性和基本安全约束
    if not initiation_check(option, obs):
        option = None
        continue

    action_chunk = vla.predict(
        images=obs.images,
        robot_state=obs.state,
        language_goal=option.language_goal,
    )

    execute_safe_prefix(action_chunk)

    new_obs = read_cameras_and_robot_state()

    if verify_success(option, new_obs):
        memory.append((option, "success"))
        option = None

    elif detect_failure(option, new_obs):
        memory.append((option, "failure"))
        option = None
        # 下一轮由高层决定恢复或替换技能

    elif option_timeout(option):
        memory.append((option, "timeout"))
        option = None
```

这只是教学框架。完整系统仍要增加异步推理、动作缓冲、安全控制、超时处理和设备通信错误保护。

### 9.2 实际数据应怎样记录？

建议每个 Option 不只保存成功与否，还保存：

$$
(s_{\mathrm{start}},\omega,k,s_{\mathrm{end}},R,\mathrm{reason})
$$

其中 `reason` 可以是：

`success`、`timeout`、`object_slip`、`IK_failure` 或 `safety_stop`。

这组数据具有三个用途。

首先可以用于训练 Option 级 Critic；其次可以分析哪一阶段反复失败；最后可以形成跨 Episode Memory，让高层避免重复选择已经证明不适合当前场景的技能。

但必须注意，失败原因标签需要可靠判定，不能仅凭终局成功与否推断它属于哪一种接触错误。

---

## 十、进一步的科研问题：技能应该固定时长，还是自适应终止？

这对应经典 Option-Critic 中的 Termination Function：

$$
\boxed{
\beta_\omega(s)
=
P(\text{terminate }\omega\mid s)
}
$$

在现代机器人中，可以使用一个可学习的终止模型：

$$
\beta_\phi(o_t,q_t,\omega)
$$

例如输入：

- 腕部 RGB 图像。
- 夹爪开合距离及力反馈。
- 物体与目标区域的相对位姿。
- 当前 Option 的语言目标。

输出技能应该结束的概率。

但实践中不能简单使用一个：

$$
\beta_\omega(s)>0.5
$$

就决定切换。

还需要考虑连续多帧一致性、目标完成后的稳定保持、推理延迟以及切换成本。对于碰撞风险，应由独立安全机制立即处理，而不应等待概率终止条件成熟。

### 10.1 一个研究型终止目标

设继续执行当前 Option 的价值为：

$$
Q_{\mathrm{continue}}(s,\omega)
$$

现在终止并重新规划的价值为：

$$
V_{\mathrm{switch}}(s)-C_{\mathrm{switch}}
$$

则可以考虑：

$$
\boxed{
\text{terminate if }
V_{\mathrm{switch}}(s)-C_{\mathrm{switch}}
>
Q_{\mathrm{continue}}(s,\omega)
}
$$

其中 $C_{\mathrm{switch}}$ 表示 VLM 重规划等待、动作切换扰动及必要的控制恢复成本。

这一形式是工程化的价值比较思想，并非本讲两篇 2026 年论文已经联合证明的最优终止定理。

它指出一个研究方向：**Option 终止应该同时考虑任务进度、未来价值与真实系统开销，而不只是经过了多少控制步。**

---

## 十一、科研实验设计：如何证明分层控制真正有效？

建议选一个包含四个以上技能的双臂任务，例如“开盒 → 取物 → 装入 → 合盖”，固定同一份低层 VLA checkpoint。

| 实验组 | 高层规划 | 技能终止 | 目的 |
|--------|--------|--------|--------|
| A | 无 | 无 | Flat VLA 基线 |
| B | 固定子任务序列 | 固定时长 | 纯层次划分收益 |
| C | VLM 动态规划 | 固定时长 | 高层规划收益 |
| D | VLM 动态规划 | 成功检测 | 终止机制收益 |
| E | D + 失败恢复 | 成功与失败反馈 | Recovery 收益 |
| F | E + 跨轨迹 Memory | 同上 | 长时序记忆收益 |

在此基础上，再加入一个实验组，将手工语言 Option 替换为 QSO 风格学习得到的技能表示，检查是否能够减少重复技能数据需求。

需要重点记录以下指标：

- 完整任务成功率与各阶段条件成功率。
- 每个 Option 的持续时间分布与实际动作步数。
- 误终止、漏终止和重复执行率。
- 高层规划器调用次数及推理墙时。
- 技能交接状态质量，例如插入前姿态误差。
- 故障后的恢复成功率。
- 真实交互数据量与额外训练计算预算。

### 两个关键公平性要求

**第一，低层 VLA 必须保持一致。** 否则 Best Hierarchy 比 Flat VLA 更好，可能只是因为它用了更强的控制器，而不是因为层次设计更合理。

**第二，任务奖励不能只看最终完成。** 应同时分析每个技能的成功情况及其交接状态。否则无法判断某个 Option 是执行失败，还是虽然完成局部目标却损害了下一阶段。

对于学习得到的 Option，还应该测试同一技能在不同场景下能否迁移，以及不同物理任务是否被错误地压缩进同一个 latent。

---

## 十二、理论边界与常见误区

**误区一：长时序任务只需要把 Action Chunk 变长。** 动作块变长可能减少推理次数，但无法自动提供任务分解、技能验证、失败恢复与高层策略。

**误区二：层次越多，机器人就越聪明。** 更多层次也意味着更多错误接口、更复杂的状态管理和额外推理延迟。一个设计不好的 Naive Hierarchy 完全可能劣于 Flat VLA。

**误区三：Option 是一个固定长度的宏动作。** 经典 Option 允许根据状态终止和中途调整；固定长度技能只是其中一种具体实现。

**误区四：语言子目标一定能够被低层 VLA 执行。** 高层规划正确不代表底层控制器具有相应技能。需要测试子目标可执行性和指令遵循能力。

**误区五：技能终止意味着后续任务肯定能完成。** 局部成功和良好的交接状态不是同一个概念，尤其在插接、双臂协作和接触丰富任务中。

**误区六：学到了连续 Option 表征，就学到了真实物理技能。** 必须验证 latent 对动作选择是否控制充分，并测试其跨环境迁移及失败恢复能力。

---

## 十三、课后思考题

**题目 1：SMDP 数值计算**

一台机器人以 50 Hz 控制，某抓取 Option 执行了 40 步。

假设每步折扣：

$$
\gamma=0.995
$$

Option 结束后：

$$
V(s')=0.7
$$

且只有最后一步获得奖励 1。

请计算：

$$
R^\omega=\gamma^{39}
$$

以及：

$$
Q(s,\omega)=R^\omega+\gamma^{40}V(s')
$$

并分析如果错误地使用 $\gamma V(s')$ 代替 $\gamma^{40}V(s')$，会引入怎样的价值偏差。

**题目 2：技能边界设计**

使用双臂机器人执行“抓取工具 → 调整工具姿态 → 插入插孔”。

请为三个 Option 分别设计启动条件、内部策略输入、成功终止条件与失败恢复规则。

要求明确对应哪些相机、关节反馈、FK/IK 计算与接触传感器。

**题目 3：科研选题**

假设已有一个冻结的 $\pi_{0.5}$ 和一个 JEPA 世界模型，你想研究：

“由世界模型预测未来子目标是否可达，再选择更合适的 Option 与终止时间。”

请设计至少三个对照：固定时长、真实成功检测、世界模型预测终止，并说明怎样避免把更高的 VLA 查询频率误认为层次规划的收益。

---

## 十四、参考论文与学术谱系

1. Dayan &amp; Hinton. *Feudal Reinforcement Learning*\. NeurIPS 1993. [原始论文及作者页面](<https://www.cs.toronto.edu/~hinton/absps/dh93.html>)
2. Sutton, Precup &amp; Singh. *Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning*\. Artificial Intelligence, 1999. [Options 奠基论文](<https://doi.org/10.1016/S0004-3702(99)00052-1>)
3. Dietterich. *Hierarchical Reinforcement Learning with the MAXQ Value Function Decomposition*\. 2000. [MAXQ 原始论文](<https://arxiv.org/abs/cs/9905014>)
4. Bacon, Harb &amp; Precup. *The Option-Critic Architecture*\. AAAI 2017. [Option-Critic 原始论文](<https://ojs.aaai.org/index.php/AAAI/article/view/10916>)
5. Wibault et al. *Q-Shaped Options for Hierarchical Reinforcement Learning*\. 2026-10-08. [近期研究及论文](<https://arxiv.org/abs/2610.12135>)
6. Hu et al. *What Matters in Orchestrating Robot Policies: A Systematic Study of Hierarchical VLA Agents*\. 2026-09-06 v2. [作者官方方法、消融与真机实验](<https://jiahenghu.github.io/hi-vla/>)
7. Zhang et al. *AtomicRL: Atomic Reinforcement Learning for Long-Horizon Robotic Manipulation*\. 2026-10-21. [延伸阅读：原子任务信用分配与瓶颈探索](<https://arxiv.org/abs/2610.30097>)。这篇与 Options 有任务分解上的联系，但重点是后训练信用分配，而不是学习完整的经典 Option 三元组。

---

**一句话总结：** 层次强化学习通过 Options 把连续低层控制封装成可选择、可执行、可终止的技能，SMDP 则使不同持续时间的技能能够进行一致的价值学习；现代长时序 VLA 的关键不仅是生成动作，还在于高层子目标、低层执行能力、技能交接、终止验证和恢复机制如何协调。
