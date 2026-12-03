# 第031讲｜主动感知与双重控制：POMDP 信念更新、信息价值与多臂协同

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 13 日

难度 ★★★★★  建议学习 20–25 分钟  前置：POMDP、贝叶斯推断、VLA、Action Chunking、世界模型

上一讲讨论了世界模型的决策充分性：模型不一定需要重建完整世界，但必须保留足够的信息，让机器人选择正确动作。

今天进一步研究一个更主动的问题：

**如果当前观测不足以做出可靠决策，机器人能否主动改变视角、移动机械臂或接触物体，从而获得完成任务所必需的信息？**

例如双臂机器人正在打开微波炉，一只机械臂控制门，另一只机械臂需要取出内部物体。固定相机可能看不清炉内目标，但腕部相机可以随着机械臂移动逐渐获得更好的视角。

这意味着机械臂的动作不仅改变物理世界，也改变机器人能够观察到的世界。

本讲从 POMDP 信念状态与贝叶斯更新出发，推导 Information Gain、Value of Information（VOI）和双重控制的基本思想，并分析两篇近期真实研究：


*原对话图组待补。*


**[MAAP: Multi-Agent Active Perception for Collaborative Manipulation](<https://arxiv.org/abs/2609.21929>)**

2026-09-18 · 双臂与多臂的角色感知模仿学习

研究如何让每条机械臂同时承担操作与视觉观察职责。

---


*原对话图组待补。*


**[ActiveAlign: Aligning Egocentric Manipulation via Active Perception](<https://arxiv.org/abs/2610.36859>)**

2026-10-27 · NVIDIA / UC San Diego

研究利用主动挥手和触觉接触，修正 Real2Sim2Real 的几何误差。

## 一、研究动机：为什么更多相机不等于主动感知？

设机器人执行：

$$
a_t=\pi_\theta(o_t,l)
$$

其中 $o_t$ 是当前图像，$l$ 是语言任务。

传统被动感知策略默认机器人只能接受当前相机提供的观察，再决定怎样操作。

但现实中，许多失败并不是由于动作生成器无法控制机械臂，而是因为执行前缺少关键环境信息。

例如，杯子被遮挡、插孔位于视角盲区、物体深度估计不准，或者双臂操作时一只手遮住另一只手的目标。

主动感知（Active Perception）的关键变化是：**观测视角本身也成为机器人可以控制的变量。**

被动感知与主动感知的决策区别

![原讲义教学示意图 1](assets/031/diagram-1.svg)

被动感知

只在固定观测下决定操作动作

![原讲义教学示意图 2](assets/031/diagram-2.svg)

主动感知

先改变视角，再根据新信息操作

教学自绘：增加摄像头数量属于多视角感知；只有机器人能够根据任务主动改变视角或信息采集方式，才构成真正的主动感知控制。

因此，主动感知不仅需要一个视觉编码器，更需要把**信息获取行为纳入规划与控制**。

---

## 二、核心理论一：POMDP 为什么适合描述主动感知？

### 2.1 从 MDP 到 POMDP

普通 MDP 假设决策时能够获得完整状态 $s_t$。

但机器人只获得传感器观测：

$$
o_t\sim O(o_t\mid s_t)
$$

真实状态可能包含被遮挡物体位置、接触摩擦、相机外参和不可直接测量的环境变量。

POMDP 可以写为：

$$
\boxed{
\mathcal P=(\mathcal S,\mathcal A,\mathcal O,T,O,R,\gamma)
}
$$

其中 $T$ 是状态转移模型，$O$ 是观测模型。

为了描述主动感知，将动作拆为：

$$
\boxed{a_t=(u_t,v_t)}
$$

$u_t$ 表示操作控制，例如抓取或推动；$v_t$ 表示感知动作，例如移动腕部相机、调整视角或执行触觉探测。

但这只是一种概念划分。在双臂机器人中，两者可能由同一组关节控制实现，因此一般并不独立。

### 2.2 Belief State：机器人对隐藏世界的概率认识

定义：

$$
\boxed{
b_t(s)=P(s_t=s\mid o_{0:t},a_{0:t-1})
}
$$

它是机器人根据历史观测和动作形成的后验状态分布。

例如一个遮挡物体有两个可能位置：

$$
b_t=
\begin{bmatrix}
P(\mathrm{Left})\\
P(\mathrm{Right})
\end{bmatrix}
=
\begin{bmatrix}
0.6\\0.4
\end{bmatrix}
$$

此时机器人不是“不知道位置”，而是具有一个可用于决策的概率表示。

如果目标状态具有马尔可夫性，且转移与观测模型正确，那么 Belief State 对历史决策是充分的：不必每一步重新输入全部原始观测序列。

这与此前的 Memory 理论联系紧密，但 Memory 并不自动等于经过概率校准的 Belief State。

## 三、贝叶斯信念更新的完整推导

POMDP 每一步包含两个阶段：预测和观测校正。

### 3.1 先根据动作预测隐藏状态

给定当前信念 $b_t(s)$ 和执行动作 $a_t$：

$$
\boxed{
b_{t+1}^{-}(s')
=
\int T(s'\mid s,a_t)b_t(s)\,ds
}
$$

其中 $b^-$ 表示得到新观测之前的预测信念。

### 3.2 根据新观测更新

机器人获得：

$$
o_{t+1}\sim O(o\mid s',a_t)
$$

根据贝叶斯定理：

$$
\boxed{
b_{t+1}(s')
=
\frac{
O(o_{t+1}\mid s',a_t)b_{t+1}^{-}(s')
}{
\int O(o_{t+1}\mid \bar s,a_t)b_{t+1}^{-}(\bar s)d\bar s
}
}
$$

这里把动作 $a_t$ 放入观测模型，是因为它可能决定新的相机位置、视野、遮挡关系或接触模式。

因此，主动感知与被动观测的数学区别不只是多了一帧图片，而是：

$$
\boxed{
O(o_{t+1}\mid s_{t+1},a_t)
}
$$

由机器人自身的动作改变。

这也说明为什么“主动看”可能有用：它改变了不同隐藏状态产生观测的概率，使原本难以区分的状态变得更容易识别。

## 四、核心理论二：Information Gain 如何度量观察价值？

### 4.1 信念熵

对于离散状态：

$$
\boxed{
H(b)=-\sum_s b(s)\log_2 b(s)
}
$$

熵越高，通常说明分布越分散。

当两个位置等概率时：

$$
b=[0.5,0.5]
$$

有：

$$
H(b)=1\ \mathrm{bit}
$$

如果机器人确定目标在左侧：

$$
b=[1,0]
$$

那么：

$$
H(b)=0
$$

### 4.2 期望信息增益

在观测之前，机器人不知道会获得哪一幅图像，因此要对未来观测求期望。

定义：

$$
\boxed{
IG(v)=
H(b_{t+1}^{-})
-
\mathbb E_{o\sim p(o\mid b_t,v)}
[H(b_{t+1}^{o})]
}
$$

在固定预测信念及观测模型下，这相当于隐藏状态和未来观测之间的条件互信息：

$$
IG(v)=I(S_{t+1};O_{t+1}\mid b_t,v)
$$

这个量衡量一个感知动作在期望意义下能够减少多少不确定性。

但必须注意：**信息增益不是任务收益。**

某个视角可能极大降低背景墙面的三维重建不确定性，却没有改善当前抓取任务所需的目标位置估计。

因此，真正的机器人主动感知需要进一步讨论决策价值。

## 五、一个可计算的例子：机器人应该先观察，还是直接抓取？

假设一个目标物体只能位于左侧或右侧，机器人目前没有其他信息：

$$
P(L)=P(R)=0.5
$$

若直接选择一个位置抓取：

$$
P(\mathrm{success})=0.5
$$

现在机器人可以执行一次探测，使摄像头以 90% 的准确率识别左右位置。

设观测为 $\hat L,\hat R$，且：

$$
P(\hat L\mid L)=0.9
$$

$$
P(\hat R\mid R)=0.9
$$

### 5.1 计算观测之后的信念

若观测到 $\hat L$：

$$
P(L\mid\hat L)
=
\frac{0.9\times0.5}
{0.9\times0.5+0.1\times0.5}
=0.9
$$

于是：

$$
b^{\hat L}=[0.9,0.1]
$$

同样地，若观察到 $\hat R$，得到：

$$
b^{\hat R}=[0.1,0.9]
$$

### 5.2 计算 Information Gain

二元熵为：

$$
H_2(p)=-p\log_2p-(1-p)\log_2(1-p)
$$

因此：

$$
H_2(0.1)\approx0.469
$$

$$
\boxed{
IG=1-0.469=0.531\ \mathrm{bits}
}
$$

### 5.3 计算任务收益

直接抓取的成功概率是 0.5，执行探测后选择观测指示的位置，成功概率为 0.9。

如果成功奖励为 1，探测成本为 0.1：

$$
V_{\mathrm{direct}}=0.5
$$

$$
V_{\mathrm{inspect}}=0.9-0.1=0.8
$$

因此主动观察的净收益为：

$$
\boxed{\Delta V=0.3}
$$

主动观察的净收益

直接抓取

# 0.50

观察后抓取

# 0.80

额外净收益

# \+0.30

教学构造的决策模型，成功奖励为 1，探测成本为 0.1，探测不改变物体真实位置。

### 一个重要反例

现在假设机器人已经有很强的先验：

$$
P(L)=0.95,\qquad P(R)=0.05
$$

即使观测器仍具有 90% 的准确率，看到“右侧”之后：

$$
P(L\mid\hat R)
=
\frac{0.95\times0.1}
{0.95\times0.1+0.05\times0.9}
\approx0.679
$$

机器人仍然应该选择左侧。

因此无论探测结果是什么，最优动作都不会改变。探测具有正的信息增益，却没有改善这一单步任务的最优成功概率。

这说明：

**有用的信息必须能够改变决策，或者改变决策所需的风险与成本估计。**

---

## 六、核心理论三：Value of Information 与双重控制

### 6.1 信息的决策价值

在感知动作不会改变物理状态、只是产生新观测的简化假设下，设当前信念为 $b$，候选操作动作为 $u$。

不额外观察时的最优任务价值：

$$
V_{\mathrm{now}}=\max_u Q(b,u)
$$

先执行视角探测 $v$，再根据结果选择动作：

$$
V_{\mathrm{after}}
=
\mathbb E_o\left[
\max_u Q(b^o,u)
\right]
$$

定义：

$$
\boxed{
VOI(v)
=
V_{\mathrm{after}}
-
V_{\mathrm{now}}
-
c(v)
}
$$

这里 $c(v)$ 是观测时间、能耗、额外运动以及可能的风险成本。

如果 $VOI(v)>0$，说明在当前模型下值得先获取信息。

但真实机器人移动腕部相机时，机械臂也在运动，会改变其后续可操作姿态。因此必须把这些状态变化纳入完整 POMDP，而不能总是假设主动观察是零物理影响的操作。

### 6.2 Belief-Space Bellman 方程

设 $\tau(b,a,o)$ 是贝叶斯信念更新函数，则：

$$
\boxed{
V^*(b)=
\max_a
\left[
r(b,a)
-c(a)
+\gamma
\mathbb E_{o'\mid b,a}
V^*(\tau(b,a,o'))
\right]
}
$$

其中：

$$
r(b,a)=\mathbb E_{s\sim b}[r(s,a)]
$$

一个动作可能立即推动物体，也可能仅仅改善下一步的信息。

这就是双重控制（Dual Control）的核心：**控制动作同时具有改变环境和获取信息的作用。**

例如，机械臂轻轻推动一个未知摩擦系数的物体，可以产生两种效果：物体发生位移，同时机器人根据位移推断摩擦和接触特性。

但如果为了获取信息而施加过大扰动，也可能导致物体翻倒。因此信息收益必须与任务代价和安全限制共同优化。

---

## 七、从理论走向多臂机器人：谁负责操作，谁负责观察？

对于双臂机器人，设两条机械臂的关节状态分别为：

$$
q_t^L,\qquad q_t^R
$$

它们各自的腕部相机位姿由 FK 得到：

$$
T_{\mathrm{cam}}^L=F_L(q_t^L)
$$

$$
T_{\mathrm{cam}}^R=F_R(q_t^R)
$$

当关节状态变化时，末端操作位置和相机视角一起变化。

因此可以将两臂职责表示为：

$$
r_i(t)\in
\{\mathrm{Manipulate},\mathrm{Perceive}\}
$$

其中 $i\in\{L,R\}$。

需要强调，这里的职责表示的是**当前运动目标由操作还是观察主导**，不是只有被分配感知职责的机械臂才会提供图像。事实上，所有腕部相机都可以持续输出视觉观测。

### 7.1 理论上的联合目标

一种研究性形式为：

$$
\boxed{
\max_{u_t,r_t}
\ \mathbb E[R_{\mathrm{task}}]
+\lambda_I IG(u_t,r_t)
-\lambda_C C_{\mathrm{motion}}(u_t)
}
$$

在满足关节限制、自碰撞、双臂互碰以及必要抓取约束的条件下，机器人同时决定如何操作和如何保持有利视角。

这里的 $\lambda_I$ 表示信息收益的重要性，$\lambda_C$ 控制动作成本。

**这个目标是对主动感知的理论抽象，并非下面的 MAAP 论文直接通过在线互信息最大化训练得到的策略。**

MAAP 实际采用的是模仿学习，从专家示教中学习角色与动作的对应关系。

---

## 八、最新论文案例一：MAAP + RAIL

2026 年 9 月 18 日 · arXiv v1 · CMU / 上海交大 / 中科大等机构

**[MAAP: Multi-Agent Active Perception for Collaborative Manipulation](<https://arxiv.org/html/2609.21929>)**

作者 Bruno N. Y. Chen、Li Kang、Heng Zhou、Xiufeng Song、Zhemeng Zhang、Jiahua Ma、Yiran Qin。

### 8.1 原始方法图

## MAAP · 作者原始 Figure 1

App source (HTML and JavaScript)

![MAAP original Figure 1 showing dual-purpose robot arms, perception-manipulation switching and RAIL architecture](<https://arxiv.org/html/2609.21929v1/teaser.png>)

原图来源：Chen et al., arXiv:2609.21929v1, Figure 1。[查看论文原始高清图](<https://arxiv.org/html/2609.21929v1/teaser.png>)。

这篇论文的重要观察是：多臂系统中，正在执行操作的机械臂本来就携带了腕部相机，不一定需要再增加一只专门负责拍摄的机械臂。

例如打开微波炉的过程中，负责开门的机械臂可以观察把手，负责取物的机械臂可以逐渐获得炉内视角。

随着任务阶段变化，两臂可以动态交换主要职责。

### 8.2 RAIL：Role-Aware Imitation Learning

论文提出 RAIL，让一个共享的 Transformer 策略同时预测每条机械臂在 Action Chunk 中的动作和角色。

对长度为 $K$ 的动作块、第 $i$ 条机械臂，构建：

$$
\boxed{
q_{k,i}=e_{\mathrm{time}}(k)+e_{\mathrm{arm}}(i)
}
$$

于是原来只按时间索引的 Action Query，扩展为按时间和机械臂共同索引。

角色网络输出：

$$
\boxed{
p_{k,i}
=
\operatorname{softmax}
(W_r D_{\mathrm{role}}(q_{k,i},Z))
}
$$

其中 $Z$ 是融合了所有腕部相机图像与本体状态的共享视觉编码。

再利用角色后验对不同动作头加权：

$$
\boxed{
\hat a_{k,i}
=
\sum_{r\in\mathcal R}
p_{k,i}(r)W^{(r)}h_{k,i}
}
$$

其中 $\mathcal R=\{\mathrm{Manipulate},\mathrm{Perceive}\}$。

除了输出头的加权，作者还通过 FiLM 调制 Action Decoder 的中间特征，使视觉观察主导的动作与实际操作主导的动作可以采用不同的特征变换。

### 8.3 联合训练目标

论文基于 ACT 的 CVAE 结构，使用：

$$
\boxed{
\mathcal L
=
\mathcal L_{\mathrm{action}}
+\lambda_r\mathcal L_{\mathrm{role}}
+\beta\mathcal L_{\mathrm{KL}}
}
$$

三项分别表示动作模仿误差、角色分类交叉熵以及 CVAE 风格潜变量的 KL 正则。

角色标注来自示教过程中的专家职责分配，而不是算法自行发现所有可能的最优观察策略。

这意味着方法具有一定可解释性，但它的泛化依赖专家协调规则和训练任务覆盖范围。

## 九、MAAP 实验：多视角和角色学习究竟各贡献多少？

论文在 RoboFactory / ManiSkill3 中评估四类任务，涵盖两臂和三臂协作。

每个设置评估 100 个 episode，每个任务的 ACT 训练使用 50 条 RGB 示教；作者报告的是单次训练结果，而不是多个训练随机种子的均值。

### 9.1 四种配置对比

四个仿真任务的平均成功率



| method | 成功率 |
| --- | --- |
| 固定相机 GV | 56.5% |
| 单腕视角 SAV | 62.5% |
| 全部腕视角 MAAP | 70% |
| MAAP + RAIL | 79.2% |



根据论文 Table 1 重绘。前 3 项主要比较感知输入方案，最后一项增加角色感知控制。

全部腕部视角相比固定相机：

$$
70.0-56.5=13.5\ \text{pp}
$$

在相同 MAAP 多相机输入下，再增加 RAIL：

$$
79.2-70.0=9.2\ \text{pp}
$$

这里必须谨慎解释：第一种差异改变了观测来源，第二种差异改变了控制架构。因此不能声称全部收益都来自“主动视角优化”，也不能把二者视为严格相同参数预算的算法比较。

### 9.2 哪类任务收益最大？

在三臂 Microwave 任务中，使用相同多腕部图像输入：

$$
47\%\rightarrow82\%
$$

提升 35 个百分点。

这与任务需要跨阶段交换观察和操作角色的特点一致。

但在没有遮挡的 Stack Cube 任务中，RAIL 只从 34% 提高至 35%；采用不同的空间视图融合方法，反而可以达到 51%。

这说明**任务的主要瓶颈可能是视角质量、跨视角特征融合，也可能是角色协调，不能对所有任务默认使用同一种复杂控制结构**。

### 9.3 真机验证

论文在双臂 ARX 平台上完成 Place Blocked Cube 任务。

固定视角 ACT

# 0/20

成功率 0%

MAAP + RAIL

# 14/20

成功率 70%

这一结果支持系统能够有效完成作者设计的遮挡场景，但真机比较同时改变了视觉输入和控制器，且每种配置仅 20 次试验。

没有单独测试“相同多相机输入、去掉 RAIL”的真机配置，因此真机增益不能独立归因于角色感知模块。

---

## 十、最新论文案例二：ActiveAlign——主动感知还能修正 Sim-to-Real 吗？

2026 年 10 月 27 日 · arXiv v1 · NVIDIA / UC San Diego

**[ActiveAlign: Aligning Egocentric Manipulation via Active Perception](<https://arxiv.org/html/2610.36859>)**

作者 Ri-Zhao Qiu、Bowen Wen、Yifeng Jiang、Chen Tessler、Eric Heiden、Xue Bin Peng、Xiaolong Wang、Stan Birchfield、Erwin Coumans。

这篇论文把主动感知从“看清目标物体”扩展到了两个更底层的物理问题：相机标定与接触位置校准。

### 10.1 原始 Figure 2：主动感知 Real2Sim2Real

## ActiveAlign · 作者原始 Figure 2

App source (HTML and JavaScript)

![ActiveAlign original Figure 2 showing offline 3D reconstruction and online active perception, waving, tactile alignment, and simulation model feedback](<https://arxiv.org/html/2610.36859v1/figs/overview_v4.png>)

原图来源：Qiu et al., arXiv:2610.36859v1, Figure 2。[查看论文高清方法图](<https://arxiv.org/html/2610.36859v1/figs/overview_v4.png>)。

### 10.2 ActiveAlign-Waving：用动作改善相机外参估计

假设机器人需要估计相机外参：

$$
T_{\mathrm{base}\rightarrow\mathrm{cam}}
\in SE(3)
$$

如果只观察机械臂的一种静止姿态，某些外参变化可能产生相似的图像，导致相机标定不稳定。

因此作者让机器人主动移动手臂，采集多个不同关节状态的 RGB-D 观测，再通过可微渲染优化相机参数。

一个简化的多帧标定目标为：

$$
\boxed{
\theta^*
=
\arg\min_\theta
\sum_{k=1}^{K}
\|
D_k-\widehat D(\theta,q_k)
\|_{\Sigma_k^{-1}}^2
}
$$

其中：

- $\theta$：需要估计的相机外参。
- $D_k$：第 $k$ 帧真实深度图。
- $\widehat D(\theta,q_k)$：在指定机器人姿态与相机外参下渲染出的深度图。
- $\Sigma_k$：深度观测噪声模型。

论文具体使用机器人 3D Gaussian Splatting 表示及可微渲染，而不只是普通的深度点云 ICP。

### 10.3 为什么主动挥手能改善标定？

从局部可辨识性角度看，定义观测对外参的 Jacobian：

$$
J_k=
\frac{\partial\widehat D(\theta,q_k)}
{\partial\theta}
$$

其近似 Fisher Information Matrix 为：

$$
\boxed{
\mathcal I(\theta)
=
\sum_{k=1}^{K}
J_k^\top\Sigma_k^{-1}J_k
}
$$

若不同姿态提供了互补的几何约束，$\mathcal I$ 的可辨识方向可能增加，外参估计更加稳定。

但不是动作幅度越大越好，而是运动需要提供足够的视差和非退化观测。过大的动作可能造成遮挡、关节限制或碰撞。

这正体现了主动感知的另一种数学目标：选择动作以提高参数可辨识性，而不仅是降低物体位置熵。

### 10.4 ActiveAlign-Touching：用触觉修正毫米级误差

即使视觉标定已经改善，机器人仍可能存在运动学误差、控制误差和局部物体定位误差。

ActiveAlign 使用触觉探测建立局部高度图，在接触力超过阈值时记录接触位置与相应机器人动作，从而修正物体表面的实际可操作位置。

这与第 025 讲的 Tactile Flow 有相似动机，但并不相同。

Tactile Flow 重点建模接触界面的切向运动；ActiveAlign-Touching 重点利用局部触觉接触定位和高度图，校正视觉估计与实际操作位置的差异。

## 十一、ActiveAlign 实验结果

### 11.1 相机标定质量

作者报告了不同平台的真实机器人分割掩码与模拟渲染掩码 IoU。

| 平台 | 单帧标定 IoU | ActiveAlign IoU |
|--------|--------|--------|
| xdof ZED-X | 0.778 | 0.812 |
| Mobile ALOHA | 0.290 | 0.722 |
| Humanoid Everyday G1 | 0.372 | 0.608 |

这些数值为论文报告的均值，表明多帧主动标定在所测试平台上获得更高的几何一致性。

### 11.2 真机精细操作

在 Unitree G1 的三个非抓取式精细操作任务中：

真机操作成功次数（每项 20 次）



| task | Keypoint Planning | ActiveAlign + Motion Primitives |
| --- | --- | --- |
| Midi Slider | 3 | 14 |
| Toggle Switch | 2 | 9 |
| Light Slider | 8 | 15 |



依据 ActiveAlign Table 2 重绘，纵轴为成功次数，非百分比。

合并三个任务，基线成功 13/60 次，ActiveAlign + Motion Primitives 成功 38/60 次。

这些结果支持主动视觉标定与触觉对齐的完整系统能够改善精细操作。但比较同时涉及物体定位、触觉补偿及运动原语，因此不能将全部成功率提升只归因于多视角标定。

论文还依赖结构化重建和局部高度图，其对高动态接触、强形变物体及大范围开放世界场景的适用性仍需要进一步验证。

---

## 十二、两篇最新论文的理论关系

| 维度 | MAAP + RAIL | ActiveAlign |
|--------|--------|--------|
| 感知动作 | 利用多臂运动改变腕部视角 | 主动挥手与触觉接触 |
| 目标不确定性 | 目标遮挡、阶段视角不足 | 相机外参与局部接触位置误差 |
| 学习与优化 | 带角色监督的 ACT 模仿学习 | 多帧标定优化、触觉高度图 |
| 机器人平台 | RoboFactory、双臂 ARX | 多套机器人数据、Unitree G1 |
| 主要局限 | 专家角色规则与任务覆盖 | 依赖几何表示、标定和接触模型 |

两者都体现了主动感知，但不应混为一种算法。

MAAP 着重解决操作过程中的**视角协同与职责分配**；ActiveAlign 着重解决机器人动作如何提供额外证据，改善相机和接触几何估计。

它们也都没有直接求解本讲完整的 POMDP Belief-Space Bellman 方程。POMDP 和 VOI 是理解与进一步推广这些方法的理论框架，而非这两篇论文已经实现的全部机制。

## 十三、与 WAM、VLA 和长时序 Memory 如何结合？

一种值得研究的方案是让 VLA 不仅生成操作 Action Chunk，也生成必要的观察动作。

定义联合动作：

$$
A_t=[A_t^{\mathrm{manip}},A_t^{\mathrm{perception}}]
$$

世界模型预测不同候选动作执行后的潜在状态与未来观测：

$$
\widehat z_{t+H}
=
F_\psi(z_t,A_t)
$$

$$
\widehat o_{t+H}
=
G_\psi(\widehat z_{t+H},A_t)
$$

再根据未来观测对信念的影响，比较候选动作的操作价值和信息价值。

研究性架构：主动感知 WAM / VLA

**多相机观测 + 本体状态 + 历史 Memory**

**Belief / Latent State 更新**

目标位置、遮挡、任务进度与关键参数不确定性

**操作候选**

抓取、推动、放置

**感知候选**

移动视角、主动接触

**World Model + Task Value + Information Value**

比较候选动作的预期后果与信息收益

**执行、CBF 过滤、重新观测及信念更新**

教学提出的研究组合，不是 MAAP、ActiveAlign 或现有 WAM 论文已经共同实现的系统。

这里需要特别注意，世界模型预测的未来图像未必能可靠反映真正的不确定性。

如果模型仅输出一个确定性未来状态，就无法直接计算贝叶斯意义上的观测信息增益。若要做完整主动感知规划，需要概率世界模型、粒子信念、多模型分歧或其他经过校准的不确定性表示。

因此，一个重要的研究问题是：**如何在不增加过大推理成本的情况下，让 WAM 估计未来观测的任务信息价值？**

## 十四、科研实验设计：如何证明收益来自主动感知？

建议在双臂抓取、遮挡取物或插入任务中，固定底层 VLA 的基础架构和示教预算，进行下列对照。

| 实验 | 观测与控制配置 | 检验假设 |
|--------|--------|--------|
| A | 固定第三人称相机 | 基础性能 |
| B | 固定相机 + 腕部相机 | 额外图像是否有效 |
| C | 多腕部相机 + 固定角色 | 多视角本身的贡献 |
| D | 多腕部相机 + 动态角色 | 角色协调是否有效 |
| E | D + 显式 VOI 规划 | 信息价值优化能否进一步提升 |

要重点区分两种情况：

第一种是机器人仅拥有更多相机，却不主动改变视角。

第二种是机器人可以根据任务需要改变机械臂位置，以获取新的观测。

因此不能只比较“是否输入腕部相机图像”，还应该记录**视角移动轨迹是否主动减少遮挡、改善物体定位，以及是否值得付出额外控制时间**。

建议记录完整任务成功率、目标可见比例、关键目标位置误差、主动观察动作次数、角色切换次数、总执行时间、多视角融合延迟和机器人能耗。

对于多臂系统，还应测量感知动作是否导致其他机械臂暂时无法执行操作、是否引入双臂互碰风险，以及控制约束是否造成任务停滞。

### 一组更严格的理论实验

在仿真中保存真实隐藏状态，对每个可选视角 $v$ 计算：

$$
IG(v)=H(b)-\mathbb E_oH(b^o)
$$

再通过真实 rollout 测量：

$$
\Delta V(v)=
\mathbb E[R\mid\text{先观察 }v]
-
\mathbb E[R\mid\text{直接操作}]
$$

然后检验两者的相关性。

若存在高信息增益却低任务收益的视角，就能直接说明只优化熵下降并不足够。

这将为引入 Task-Conditioned VOI 提供更有说服力的实验依据。

## 十五、常见误区

**误区一：增加相机一定提高任务成功率。** 多视角还需要正确的时空标定、特征融合和控制策略；额外图像也可能增加延迟和冗余信息。

**误区二：信息增益越大，观察动作越值得执行。** 信息增益衡量统计不确定性降低，未考虑任务收益、观测代价和安全风险。

**误区三：主动感知必须由独立机械臂完成。** MAAP 展示了操作机械臂兼任感知职责的可行性，但也没有证明它普遍优于专用相机平台。

**误区四：机器人只要记住过去的图像，就具有正确的 Belief State。** Memory 的内容可能不完整、未经概率校准，甚至保留过期的物体状态。

**误区五：主动触觉探测完全无风险。** 探测动作本身可能移动物体、产生接触力或者破坏原本稳定的抓取，必须遵守控制和安全约束。

## 十六、课后思考题

**题目 1（贝叶斯推导）**

一个物体位于左侧的概率为 0.7，右侧为 0.3。机器人有一个准确率为 80% 的对称左右识别传感器。

假设观测显示“右侧”，请计算：

$$
P(R\mid\hat R)
$$

然后判断机器人是否应该改变原本选择左侧抓取的决定。

进一步计算此次观测之前的期望信息增益。

**题目 2（科研设计）**

如果双臂 VLA 可以让一只机械臂移动到更有利于观察目标的位置，但这种移动需要额外 2 秒，并且会推迟另一只机械臂的操作，你会如何设计奖励函数或 VOI 准则，判断观察是否值得？

要求区分信息收益、任务成功率变化、运动成本和安全风险，并设置至少两个不使用显式信息价值的公平基线。

## 十七、参考文献

1. Kaelbling, L. P., Littman, M. L. &amp; Cassandra, A. R. *Planning and Acting in Partially Observable Stochastic Domains*\. Artificial Intelligence, 1998. [经典 POMDP 论文](<https://doi.org/10.1016/S0004-3702(98)00023-X>)
2. Bajcsy, R. *Active Perception*\. Proceedings of the IEEE, 1988. [主动感知奠基论文](<https://doi.org/10.1109/5.5968>)
3. Zeng et al. *ActiveUMI: Robotic Manipulation with Active Perception from Robot-Free Human Demonstrations*\. 2025. [主动感知示教研究](<https://arxiv.org/abs/2510.01607>)
4. Chen et al. *MAAP: Multi-Agent Active Perception for Collaborative Manipulation*\. 2026-09-18. [本讲主要论文及原始图表](<https://arxiv.org/html/2609.21929>)
5. Qiu et al. *ActiveAlign: Aligning Egocentric Manipulation via Active Perception*\. 2026-10-27. [最新论文全文及原始图表](<https://arxiv.org/html/2610.36859>)
6. Tang et al. *PO-PDDL: Learning Symbolic POMDPs from Visual Demonstrations for Robot Planning Under Uncertainty*\. 2026. [延伸阅读：符号 POMDP 与部分可观测任务规划](<https://arxiv.org/abs/2606.15654>)

---

**一句话总结：** 主动感知将“如何获得信息”纳入机器人决策；POMDP 通过 Belief State 描述隐藏世界的不确定性，Information Gain 衡量观测能够减少多少不确定性，而 Value of Information 进一步判断这些信息是否值得付出真实动作成本获取。对于多臂 VLA，操作与观察不再必然是两个独立职责。
