# 第033讲｜世界模型的鲁棒决策：从 Min-Max 博弈、潜空间扰动到 Conformal Prediction

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 15 日

难度 ★★★★★  建议学习 20–25 分钟  前置：World Model、RSSM、KL 散度、MPC、概率论、CBF

上一讲讨论了 VLA 的异步推理与动作块复用，重点解决推理和执行之间的时序问题。今天转向闭环控制中更根本的问题：

**即使世界模型能够快速预测未来，如果它预测的是一个过于乐观的未来，机器人应该如何选择动作？**

例如，机器人用铲子将煎蛋滑入盘子。相同的铲子运动，在不同摩擦条件下可能产生完全不同的后果：有时煎蛋顺利滑入盘中，有时却发生翻转或掉落。

机器人无法仅凭当前图像准确知道接触摩擦和物体惯性。如果世界模型只预测“最可能的未来”，它可能选择在平均条件下表现良好、却对微小变化非常脆弱的动作。

本讲从鲁棒优化（Robust Optimization）出发，推导潜空间中的最坏情况决策，并介绍如何利用 Conformal Prediction（保形预测）校准不确定性集合，避免世界模型想象出根本不可能发生的危险。

最新论文案例为卡内基梅隆大学 2026 年 10 月发表的 **LUCID**。

本讲论文 · 作者原始 Figure 1

## LUCID 原始方法总览

App source (HTML and JavaScript)

![Seo and Bajcsy 2026 LUCID original Figure 1, robot serving egg, probabilistic latent world model, calibrated plausible latent disturbances and robust policy steering](<https://arxiv.org/html/2610.07599v1/main_compressed.png>)

Seo &amp; Bajcsy, *Modeling Latent Disturbances for Robust Decision-Making in World Models*, arXiv:2610.07599v1, Figure 1。[查看作者原图](<https://arxiv.org/html/2610.07599v1/main_compressed.png>)。

## 一、背景：世界模型为什么会过度乐观？

设视觉世界模型使用编码器将历史观测压缩为潜在状态：

$$
z_t=E_\psi(o_{\leq t},a_{<t})
$$

再根据当前动作预测未来：

$$
\boxed{
z_{t+1}\sim p_\theta(z_{t+1}\mid z_t,a_t)
}
$$

其中：

- $o_{\leq t}$：历史相机图像及其他观测。
- $z_t\in\mathbb R^d$：世界模型内部潜在状态。
- $a_t$：机器人动作。
- $p_\theta$：学习到的概率动力学模型。

真实机器人却可能受到不可观测扰动 $d_t$ 的影响：

$$
s_{t+1}=F(s_t,a_t,d_t)
$$

这里 $d_t$ 可以包含摩擦变化、负载变化、接触状态转移和微小执行误差。

问题在于，训练数据中这些扰动并不总是具有显式标签。世界模型只能通过观测结果学习其隐含影响。

于是我们面临三种情况：

| 世界模型输出 | 可能的物理解释 | 决策风险 |
|--------|--------|--------|
| 最可能的预测 | 平均或常见接触条件 | 忽略低概率失败 |
| 任意最坏潜状态 | 允许随意修改 latent | 想象不可能的失败 |
| 合理范围内最坏预测 | 考虑有证据支持的不利变化 | 更接近鲁棒决策目标 |

第一种可能过于乐观，第二种可能过度悲观。

真正需要的，是第三种：**Pessimistic but Plausible Imagination（悲观但合理的未来想象）**。

## 二、核心理论一：从期望控制到 Min-Max 鲁棒控制

### 2.1 普通期望优化

假设机器人选择动作 $a$，扰动 $d$ 服从估计分布 $p(d)$，动作代价为：

$$
J(a,d)
$$

普通期望优化为：

$$
\boxed{
a_{\mathrm{nom}}^*
=
\arg\min_a
\mathbb E_{d\sim p(d)}[J(a,d)]
}
$$

它关注的是平均结果。

例如，机器人希望尽快将物体从铲子上滑下。平均条件下快速倾斜可能成本最低。

但当摩擦较大时，快速倾斜可能令物体突然翻转。

### 2.2 鲁棒优化

设扰动来自一个合理集合：

$$
d\in\mathcal D
$$

则鲁棒决策为：

$$
\boxed{
a_{\mathrm{rob}}^*
=
\arg\min_{a\in\mathcal A}
\max_{d\in\mathcal D}
J(a,d)
}
$$

这里出现两个对抗目标：

机器人选择使代价最低的动作，而“对手”选择集合内使代价最高的扰动。

这形成一个零和动态博弈。

需要注意，$d$ 并非真的有一个恶意智能体在控制机器人。它是数学上用来代表未知或不利物理变化的变量。

### 2.3 数值例子：平均最优为什么不一定鲁棒？

考虑两个动作：快速倾斜与缓慢倾斜。

| 动作 | 正常摩擦下代价 | 不利摩擦下代价 |
|--------|--------|--------|
| 快速倾斜 | 0 | 10 |
| 缓慢倾斜 | 2 | 2 |

假设正常摩擦占 90%，不利摩擦占 10%。

期望成本：

$$
\mathbb E[J(\mathrm{Fast})]=0.9(0)+0.1(10)=1
$$

$$
\mathbb E[J(\mathrm{Slow})]=2
$$

所以期望优化选择快速倾斜。

但最坏情况：

$$
\max_dJ(\mathrm{Fast},d)=10
$$

$$
\max_dJ(\mathrm{Slow},d)=2
$$

所以鲁棒优化选择缓慢倾斜。

不同决策准则得到不同动作

期望成本最优

## 快速倾斜

期望代价 1

最坏成本最优

## 缓慢倾斜

最大代价 2

教学构造的两扰动决策问题，不是 LUCID 论文的实验数据。

但是如果最坏扰动根本不可能发生，Min-Max 就可能让机器人变得不必要地保守。

因此，鲁棒优化的核心并不只是求解 Min-Max，而是**如何定义合理的扰动集合 $\mathcal D$**。

---

## 三、核心理论二：潜空间中如何定义物理上合理的扰动？

传统控制中，扰动可能有明确的物理单位：

$$
d_t=
[\Delta m,\Delta\mu,\Delta f_{\mathrm{external}}]
$$

但在 VLA / WAM 的潜空间中：

$$
z_t\in\mathbb R^d
$$

每一维 latent 往往没有直接的物理意义。

如果简单令：

$$
\|\Delta z\|_2\leq\epsilon
$$

就会出现问题：潜变量距离很近，不代表对应的物理运动一定合理。

例如，一个 latent 变化可能意味着物体平滑滑动，另一个相似幅度的变化却可能意味着物体瞬间穿过桌面。

两者的欧氏距离可能相近，但物理合法性完全不同。

### 3.1 不再扰动状态，而是扰动状态转移分布

LUCID 的核心思想是：把扰动定义为一个替代的潜空间转移分布。

名义世界模型：

$$
p_\theta(z'\mid z,a)
$$

扰动后的世界模型：

$$
q_d(z'\mid z,a)
$$

于是优化目标变为：

$$
\boxed{
a_{\mathrm{rob}}^*
=
\arg\min_a
\max_{q_d\in\mathcal F(z,a)}
\mathbb E_{z'\sim q_d}
[J(z')]
}
$$

其中 $\mathcal F(z,a)$ 是合理的潜在动力学集合。

它不是任意扰动，而是对已学习的转移分布进行受约束修改。

这实际上更接近一种**分布鲁棒优化（Distributionally Robust Optimization）**，因为内层对手选择的是下一状态的概率分布，而不只是一个扰动向量。

## 四、如何用 KL 散度限制扰动？

### 4.1 定义 KL 不确定性集合

LUCID 使用：

$$
\boxed{
D_{\mathrm{KL}}
\left(
q_d(\cdot\mid z,a)
\parallel
p_\theta(\cdot\mid z,a)
\right)
\leq
\epsilon_{\mathrm{KL}}
}
$$

这里是 $D_{\mathrm{KL}}(q_d\|p_\theta)$，顺序不能随意交换。

KL 散度定义为：

$$
D_{\mathrm{KL}}(q\|p)
=
\mathbb E_{z'\sim q}
\left[
\log\frac{q(z')}{p(z')}
\right]
$$

如果两个分布相近，KL 散度较小。

如果扰动模型大幅偏离名义模型，则 KL 增大。

### 4.2 Gaussian World Model 的具体形式

假设名义动力学为：

$$
p_\theta(z'\mid z,a)
=
\mathcal N(\mu,\Sigma)
$$

扰动模型为：

$$
q_d(z'\mid z,a)
=
\mathcal N(\mu+\Delta\mu,\Sigma_d)
$$

其中 $\Sigma_d\succ0$ 是合法协方差矩阵。

则两高斯分布的 KL 为：

$$
\boxed{
\begin{aligned}
D_{\mathrm{KL}}(q_d\|p_\theta)
=\frac12\Big[
&\operatorname{tr}(\Sigma^{-1}\Sigma_d)\\
&+\Delta\mu^\top\Sigma^{-1}\Delta\mu-d\\
&+\log\frac{\det\Sigma}{\det\Sigma_d}
\Big]
\end{aligned}
}
$$

这里 $d$ 是潜变量维度，不是扰动符号。

如果协方差相同，即 $\Sigma_d=\Sigma$，则：

$$
\boxed{
D_{\mathrm{KL}}
=
\frac12\Delta\mu^\top\Sigma^{-1}\Delta\mu
}
$$

这说明它使用的是由预测协方差加权的距离。

在名义模型预测方差很小的方向上，较小的均值移动就可能产生较大 KL；预测本身不确定的方向，则允许相对更大的扰动。

但要谨慎：**预测协方差大不代表物理变化一定合理**。如果世界模型的概率分布本身存在失真，KL 约束仍可能包含不真实的状态转移。

### 4.3 一个更直观的分布鲁棒数值例子

继续使用上一节的两种摩擦条件。

名义模型认为不利摩擦的概率为：

$$
p_{\mathrm{bad}}=0.1
$$

扰动模型把它重新加权为：

$$
q_{\mathrm{bad}}=q
$$

对于 Bernoulli 分布：

$$
\boxed{
D_{\mathrm{KL}}(q\|p)
=
q\ln\frac{q}{p}
+
(1-q)\ln\frac{1-q}{1-p}
}
$$

若限制：

$$
D_{\mathrm{KL}}(q\|0.1)\leq0.2
$$

则在该约束下，最大的 $q$ 约为：

$$
q_{\max}\approx0.3325
$$

快速倾斜的最坏期望代价约为：

$$
10q_{\max}\approx3.325
$$

而缓慢倾斜仍为 2。

因此，鲁棒决策会从快速倾斜切换为缓慢倾斜。

相比直接假设“不利扰动必定发生”，这种分布鲁棒方式还保留了名义概率模型提供的信息。

---

## 五、核心问题：KL 约束是否足以排除虚假的未来？

答案是否定的。

一个学习得到的世界模型，可能对某些训练集外状态分配非零、甚至不合理地高的概率。

因此即使满足：

$$
D_{\mathrm{KL}}(q_d\|p_\theta)\leq\epsilon_{\mathrm{KL}}
$$

也不意味着所有生成状态都属于真实系统的可行状态。

LUCID 又加入了分布内约束（In-Distribution Constraint）。

设：

$$
s_{\mathrm{OOD}}(z')
$$

表示下一潜在状态的异常程度，分数越高越偏离训练分布。

要求：

$$
\boxed{
s_{\mathrm{OOD}}(z')\leq\epsilon_{\mathrm{OOD}}
}
$$

在完整的分布形式中，这一限制可以施加在候选下一状态的支持区域或采样状态上。

最终需要同时满足：

$$
\boxed{
\mathcal F(z,a)
=
\left\{
q_d:
\begin{array}{l}
D_{\mathrm{KL}}(q_d\|p_\theta)\leq\epsilon_{\mathrm{KL}}\\
\text{候选状态满足 ID 约束}
\end{array}
\right\}
}
$$

LUCID 具体采用基于 Flow Matching 的潜变量密度评分器估计 OOD 分数，并通过软惩罚处理不确定性约束。

这给世界模型增加了两层约束：

- KL 约束：这个未来与名义动力学预测是否一致？
- OOD 约束：这个未来是否仍处于模型有数据支持的状态区域？

两者相关，但解决的问题并不相同。

## 六、核心理论三：Conformal Prediction 如何校准不确定性集合？

上面的两个约束都存在未知阈值：

$$
\epsilon_{\mathrm{KL}},\qquad
\epsilon_{\mathrm{OOD}}
$$

阈值太小，会漏掉真实可能发生的不利状态。

阈值太大，又会包含大量不合理的悲观想象。

这时可以使用 Conformal Prediction（CP）进行数据驱动校准。

### 6.1 Split Conformal 的基本推导

假设训练结束后，额外保留 $n$ 个校准样本，计算非一致性分数：

$$
s_1,s_2,\ldots,s_n
$$

这里分数越大，表示样本与模型预测越不一致。

将其从小到大排序：

$$
s_{(1)}\leq\cdots\leq s_{(n)}
$$

给定允许的失覆盖率：

$$
\alpha\in(0,1)
$$

定义：

$$
\boxed{
k=
\left\lceil(n+1)(1-\alpha)\right\rceil
}
$$

当 $k\leq n$ 时，选择：

$$
\boxed{
\epsilon=s_{(k)}
}
$$

在校准分数与未来测试分数可交换（Exchangeable），且评分函数已经固定的条件下：

$$
\boxed{
P(s_{\mathrm{test}}\leq\epsilon)\geq1-\alpha
}
$$

它提供一个有限样本、分布无关的**边际覆盖保证**。

### 6.2 数值例子

假设保留 99 个独立校准单位，希望达到至少 90% 的边际覆盖率：

$$
n=99,\quad\alpha=0.1
$$

因此：

$$
k=\lceil100\times0.9\rceil=90
$$

取排序后的第 90 个非一致性分数作为阈值。

这不是说每个具体机器人状态都有 90% 的安全概率，而是说在可交换的校准与测试条件下，未来分数落入集合的边际概率至少达到规定水平。

### 6.3 为什么机器人必须按轨迹校准？

机器人轨迹中的相邻帧高度相关。

例如第 20 帧和第 21 帧往往只有极小状态变化。如果把它们视为两个独立校准样本，就会高估有效样本数量。

LUCID 的处理方式是先计算每条轨迹中的最大非一致性分数：

$$
\boxed{
S(\tau_i)=\max_{t=1,\ldots,T-1}s_t^{(i)}
}
$$

然后以轨迹为校准单位：

$$
\epsilon^{\mathrm{traj}}
=
\operatorname{Quantile}_{1-\alpha}
\{S(\tau_i)\}
$$

在整条校准轨迹与测试轨迹可交换、轨迹长度和评分协议一致等前提下：

$$
\boxed{
P\left(
s_t^{\mathrm{test}}\leq
\epsilon^{\mathrm{traj}},\ \forall t
\right)\geq1-\alpha
}
$$

这样可以允许同一条轨迹内部存在时间相关性。

但是，这个保证有十分重要的边界：

**CP 校准的是分数覆盖率，不是机器人无碰撞率，也不是任务成功率。**

而且部署后如果机器人主动选择全新的动作、改变观测分布，校准轨迹与实际轨迹的可交换性可能不再成立。

因此不能把“90% 的 Conformal Coverage”直接表述为“机器人具有 90% 的安全保证”。

---

## 七、核心理论四：如何求解潜空间中的动态博弈？

LUCID 将扰动模型参数化为一个可训练网络：

$$
\pi_d(z,a)
=
(\Delta\mu,\Delta\Sigma)
$$

或对于离散潜变量：

$$
\pi_d(z,a)=\Delta\phi
$$

其中 $\phi$ 可以表示分类潜变量转移的 logits。

扰动网络的目标是让预测结果更不利，同时避免严重违反 KL 和 OOD 约束。

定义：

$$
[x]_+=\max(x,0)
$$

可以构造一个软约束优化目标：

$$
\boxed{
\begin{aligned}
\max_{\pi_d}\quad
\mathbb E_{z'\sim q_d}
\Big[
&J(z')\\
&-\lambda_{\mathrm{OOD}}
[s_{\mathrm{OOD}}(z')-\epsilon_{\mathrm{OOD}}]_+
\Big]\\
&-\lambda_{\mathrm{KL}}
[D_{\mathrm{KL}}(q_d\|p_\theta)-\epsilon_{\mathrm{KL}}]_+
\end{aligned}
}
$$

然后机器人选择在该扰动条件下代价更低的动作。

LUCID 的两方优化过程

**机器人控制器**

选择动作 $a$，降低未来代价

名义概率世界模型

**潜空间扰动网络**

寻找合理的不利未来 $q_d$

**KL 约束**

保持动力学相似

**OOD 约束**

排除分布外想象

**鲁棒动作选择或安全过滤**

依据 LUCID 原理整理的教学流程，非原论文 Figure 1 的复制。

实际求解并不容易。潜在状态可能达到上千维，动作也可能有多个自由度。

作者使用可微潜在动力学和对抗式强化学习近似求解，而不是对全部潜在概率分布进行精确穷举。

因此它没有全局最优鞍点保证；软惩罚约束也可能在优化误差下被违反。

---

## 八、最新论文案例：LUCID

2026 年 10 月 6 日 · arXiv v1 · Carnegie Mellon University Robotics Institute

**[Modeling Latent Disturbances for Robust Decision-Making in World Models](<https://arxiv.org/abs/2610.07599>)**

作者：Junwon Seo、Andrea Bajcsy。

项目名 LUCID 表示 *Latent-space Uncertainty-Calibrated In-distribution Disturbance*。

这篇论文将上述理论用于两个机器人决策接口：Latent Safety Filtering（潜空间安全过滤）和 Sample-and-Verify（多候选动作验证）。

### 8.1 应用一：潜空间安全过滤

给定原始任务策略：

$$
a_t^{\mathrm{task}}=
\pi^{\mathrm{task}}(z_t)
$$

安全过滤器判断该动作在合理最坏动力学下是否会进入失败状态。

如果判断仍满足安全条件，则继续使用原始动作；否则执行学到的鲁棒后备动作。

形式上：

$$
\boxed{
a_t=
\begin{cases}
\pi^{\mathrm{task}}(z_t),&\text{鲁棒安全值为正}\\
\pi_{\mathrm{safe}}(z_t),&\text{否则}
\end{cases}
}
$$

与第 027 讲 CBF 不同，LUCID 使用学习得到的潜空间安全价值和概率动力学进行过滤，而不是直接从已知连续物理约束求解 CBF-QP。

### 8.2 应用二：Sample-and-Verify

原始 VLA 一次生成多个候选 Action Chunk：

$$
A^{(1)},\ldots,A^{(K)}
$$

世界模型对每个候选生成合理最坏情况下的未来状态，再计算任务代价：

$$
\boxed{
A^*=
\arg\min_{A^{(k)}}
\max_{q_d\in\mathcal F}
\mathbb E_{q_d}[J(A^{(k)})]
}
$$

论文在 $\pi_{0.5}$ 上采样：

$$
K=8
$$

每个动作块：

$$
H=16
$$

然后选择在合理不利条件下仍然具有较好任务结果的候选。

这与第 030 讲的决策充分性有直接联系：世界模型不必完美重建每一个未来像素，但必须能够正确区分具有不同任务后果的候选动作。

## 九、作者原始实验图：乐观想象为什么会失败？

LUCID · 原始 Figure 7：煎蛋搬运真机

## LUCID Original Figure 7

App source (HTML and JavaScript)

![Original Figure 7 LUCID, comparing unfiltered teleoperation, nominal latent safety filtering, and robust latent safety filtering during real egg serving](<https://arxiv.org/html/2610.07599v1/egg_qualitative_compressed.png>)

作者原图：Seo &amp; Bajcsy, arXiv:2610.07599v1, Figure 7。[打开原始高清图](<https://arxiv.org/html/2610.07599v1/egg_qualitative_compressed.png>)。

图中三列分别代表：

- 未经过滤：动作导致煎蛋滑出盘子或翻转。
- 名义安全过滤：依赖乐观世界模型，干预时间过晚。
- 鲁棒安全过滤：在合理不利未来下提前发现风险，并选择更保守的控制修正。

需要注意，论文中的“煎蛋掉落或翻转”是任务定义的失败，并不等价于涵盖人员、设备和环境风险的完整工业安全标准。

---

## 十、论文实验结果：LUCID 实际改善了多少？

### 10.1 仿真：Block Pouring

作者先在视觉积木倾倒任务中训练世界模型，再随机改变质量、摩擦和恢复系数，使机器人无法直接观察扰动参数。

每种策略配置评估 2,000 条轨迹。

随机物理参数下的任务结果



| method | 任务成功率 | 任务失败率 |
| --- | --- | --- |
| DreamerV3 原始 | 44% | 54% |
| DreamerV3 + LUCID | 73% | 19% |
| DP 原始 | 55% | 42% |
| DP + LUCID | 63% | 24% |



来源：论文 Table IV。成功与失败可能不相加为 100%，因为还有超时或其他评测状态。

对 DreamerV3 而言，失败率下降 35 个百分点，成功率提高 29 个百分点。

对 Diffusion Policy 而言，失败率下降 18 个百分点，成功率提高 8 个百分点。

更有意思的是，论文加入了未正确校准的扰动对照 UnConf.。它在部分仿真设置中把失败率降得很低，但同时使任务成功率接近甚至等于零。

这揭示了一个重要陷阱：

**机器人几乎不完成任务，也可能具有很低的失败率。**

因此不能只评估“有没有进入失败集合”，还必须同时测量成功率、超时、停滞、恢复代价及有效任务进度。

### 10.2 真机：Franka Research 3 煎蛋操作

真机采用两路 RGB 相机、7 维关节位置观测，机器人以 15 Hz 执行末端动作。

作者收集 900 条遥操作轨迹来训练带失败判别能力的世界模型，另使用 50 条保留轨迹校准不确定性集合。Diffusion Policy 与微调的 $\pi_{0.5}$ 使用相同的 300 条成功示教进行训练。

作者原始 Figure 9 · 真机成功率

## LUCID Original Figure 9

App source (HTML and JavaScript)

![Original Figure 9 LUCID hardware success rates for diffusion policy and pi0.5 safety filtering and pi0.5 sample-and-verify](<https://arxiv.org/html/2610.07599v1/egg_policy_results_compressed.png>)

原图：Seo &amp; Bajcsy, arXiv:2610.07599v1, Figure 9。每种设置 20 次试验；误差线反映有限试验的不确定性。[查看高清原图](<https://arxiv.org/html/2610.07599v1/egg_policy_results_compressed.png>)。

| 真机实验 | 原始策略 | Nominal | LUCID |
|--------|--------|--------|--------|
| Diffusion Policy 安全过滤 | 10% | 50% | **75%** |
| $\pi_{0.5}$ 安全过滤 | 40% | 45% | **70%** |
| $\pi_{0.5}$ Sample-and-Verify | 40% | 35% | **70%** |

在 Sample-and-Verify 中，LUCID 相较 Nominal 的成功率从 35% 升至 70%。

对应失败比例从 65% 降至 30%，即相对减少约：

$$
\frac{0.65-0.30}{0.65}\approx53.8\%
$$

这是论文所报告约 54% 失败率下降的一个具体来源。

但这三个实验的对照机制不同，不能简单将其并成一个统一的“VLA 提升幅度”。而且每个真机配置只有 20 次试验，较小的差异尚需更多随机种子和重复实验验证。

### 10.3 为什么本研究比简单的 Worst-of-N 更有意义？

随机采样多个未来，再挑最差的一个，是很直接的悲观估计方法。

但这种方法依赖采样是否真正覆盖少见不利结果；增加样本数还会增加推理成本。

LUCID 则显式训练一个扰动模型，寻找不利但受约束的潜在状态转移。

它并不是保证一定找到了真实最坏情况，而是把悲观预测变成一个可优化的目标，同时用统计校准限制不合理想象。

---

## 十一、理论边界：LUCID 并不等于经过认证的安全世界模型

从科研角度，必须特别区分五类限制。

**第一，潜在扰动仍然依赖世界模型的表征能力。** 如果训练数据完全没有某种接触失败模式，扰动网络不能保证凭空生成正确的物理后果。

**第二，Conformal Prediction 不保证分布外覆盖。** 如果真实部署改变了扰动分布或任务条件，原有轨迹可交换性可能失效。

**第三，OOD 分数只能提供训练分布支持度的代理。** 它不能严格证明生成的图像或运动满足牛顿动力学、接触互补条件及机器人运动学约束。

**第四，软约束优化未必严格满足 KL 和 OOD 限制。** 必须在实验中统计约束违反率，而不能因为写出了惩罚项便声称每个生成结果都严格可行。

**第五，求解 Min-Max 动态博弈存在近似误差。** 在高维潜空间中，局部最优、训练不稳定及对手策略不足，都可能让所谓“最坏情况”不够悲观。

这些局限均与作者的论文讨论一致。

## 十二、与此前几讲的联系

| 已讲方法 | 核心问题 | 本讲补充的能力 |
|--------|--------|--------|
| 第 022 讲 Q-Guided Flow | 如何提高动作价值 | 优化前考虑不利动力学 |
| 第 027 讲 CBF | 如何满足已知安全约束 | 处理潜空间中的未知后果 |
| 第 028 讲 GP Uncertainty | 当前输入是否陌生 | 构造未来转移的不确定性集合 |
| 第 029 讲反事实恢复 | 哪种干预值得采取 | 在动作执行前筛选鲁棒候选 |
| 第 030 讲决策充分性 | 世界模型需要预测什么 | 要求候选排序在扰动下依然可靠 |
| 第 032 讲异步 Action Chunk | 何时重规划 | 重规划时如何考虑不利未来 |

其中最值得区分的是 CBF 和 LUCID。

CBF 主要基于明确的动力学与安全函数，在适用条件下论证安全集合的前向不变性。

LUCID 基于学习得到的潜变量动力学，以鲁棒预测改善安全过滤与动作选择，但不能无条件继承经典 CBF 的硬安全保证。

因此两者并非简单替代关系。

---

## 十三、对 WAM、PGWM 和长时序动作块的科研启示

假设已经有一个冻结 VLA：

$$
A_t=\pi_\theta(o_t,l)
$$

以及一个能够预测未来潜状态的世界模型：

$$
\hat z_{t+k}=F_\psi(z_t,A_{t:t+k-1})
$$

传统动作块验证器通常对比：

$$
E_t=
\|\hat z_t-z_t^{\mathrm{obs}}\|
$$

当误差超过阈值时，截断或重新规划。

但今天的理论提示了一个新的可能：

**除了检查世界模型预测是否和现实一致，还可以在动作执行前，主动搜索潜空间中合理的不利未来。**

例如，生成多个候选动作块：

$$
A^{(1)},\ldots,A^{(K)}
$$

并计算：

$$
\boxed{
R(A^{(k)})
=
\max_{q_d\in\mathcal F}
\mathbb E_{q_d}
[J(A^{(k)})]
}
$$

然后选择鲁棒代价较低的动作块。

这与纯粹的 Latent Consistency Verification 不同。

Consistency Verification 检测的是**执行后是否偏离预测**；Robust Imagination 检查的是**执行前某个动作是否可能对不利变化过于敏感**。

两者可以互补，但不能直接把大预测误差视为高最坏情况代价，也不能把鲁棒代价高直接视为动作必然失败。

### 一个研究型联合流程

**VLA / WAM · 多候选 Action Chunk**

**概率世界模型 + Conformal 校准**

**合理的最坏情况预测与候选评分**

**执行选中动作前缀 + 底层安全约束**

**观测验证、异常检测和必要时重规划**

根据本讲理论设计的研究型组合，不是 LUCID 或 PGWM 已经验证的统一系统。

对于现有采用确定性 JEPA latent predictor 的系统，还需要注意：LUCID 假设有显式概率转移分布。

因此不能直接把确定性的：

$$
\hat z_{t+1}=F_\psi(z_t,a_t)
$$

代入 Gaussian KL 约束，就声称已经复现了 LUCID。

需要先建立经过校准的概率预测模型，例如使用概率动力学头、模型集成或其他不确定性估计方式，并验证其多步预测覆盖。

## 十四、建议开展的科研实验

建议优先使用 LIBERO 中具有显著接触不确定性的任务，固定同一份 VLA checkpoint、示教数据和评测初始状态，分别测试以下配置。

| 实验 | 未来预测方式 | 研究问题 |
|--------|--------|--------|
| A | 名义 WM | 基准成功率 |
| B | 随机采样 Worst-of-N | 普通悲观采样是否足够 |
| C | 未校准潜变量扰动 | 任意悲观优化的影响 |
| D | KL 约束扰动 | 动力学相似性贡献 |
| E | KL + OOD + Conformal | 完整鲁棒预测机制 |

关键消融不能只记录成功率，还应同时报告：

- Task Success Rate：任务成功率。
- Failure Rate：任务定义的失败率。
- Intervention Rate：鲁棒过滤或重规划触发比例。
- False Intervention Rate：在本来会成功的执行中产生不必要干预的比例。
- Empirical Coverage：潜空间转移及轨迹级校准覆盖率。
- Worst-case Regret：候选动作在实际物理扰动下相对最优动作的代价差。
- End-to-End Latency：候选生成、世界模型预测、扰动优化及最终控制的墙时延迟。

尤其应分别设置两类分布偏移。

一类是训练时已覆盖但测试时参数不同的物理变化，例如摩擦系数和物体重量在训练范围内变化。

另一类是真正的 OOD 变化，例如新的接触材料、新的运动模式或未出现过的动力学失效。

这样才能区分方法是否只在训练扰动集合内有效，还是对更广泛的新环境具有鲁棒泛化。

对于 Conformal Prediction，应按轨迹划分训练、校准和评估集合，不要将同一个 episode 的不同帧同时用于校准与最终评估。

## 十五、常见误区

**误区一：最坏情况优化一定更安全。** 如果扰动集合过宽、错误或包含不真实状态，策略可能过度保守甚至完全不完成任务。

**误区二：KL 散度小意味着两个物理系统相似。** KL 衡量的是所建模概率分布的差异；如果 latent 和概率模型没有正确表达真实动力学，其物理解释仍可能失败。

**误区三：Conformal 90% Coverage 意味着机器人 90% 安全。** 它只是指定评分事件在可交换性假设下的边际覆盖性质。

**误区四：OOD 检测能够识别所有不可能的未来。** 学习得到的密度评分器不能严格验证接触、碰撞与动力学可行性。

**误区五：鲁棒动作成功率提高就说明世界模型整体更准确。** 鲁棒优化可能改善候选选择，却不一定降低名义状态预测误差，两者应独立评测。

---

## 十六、课后思考题

**题目 1：数学推导**

假设名义世界模型输出一维高斯：

$$
p(z')=\mathcal N(0,1)
$$

扰动模型为：

$$
q(z')=\mathcal N(\delta,1)
$$

且 KL 约束为：

$$
D_{\mathrm{KL}}(q\|p)\leq0.125
$$

请推导 $\delta$ 的最大允许绝对值，并讨论如果方差由 1 降为 0.25，在相同 KL 预算下允许的均值扰动如何改变。

**题目 2：科研实验设计**

某个 $\pi_{0.5}$ 动作块在名义世界模型中成功率很高，但在摩擦系数变化后的真机上经常失败。你有一个已经训练完成的 JEPA 世界模型，并希望引入合理的最坏情况动作选择。

请设计实验，回答三个问题：怎样构造概率潜在动力学？怎样按轨迹校准扰动集合？怎样通过相同候选动作集的反事实执行，证明收益确实来自更准确的鲁棒排序，而不是候选数量增加？

## 十七、参考文献

1. Seo, J. &amp; Bajcsy, A. *Modeling Latent Disturbances for Robust Decision-Making in World Models*\. arXiv, 2026-10-06. [本讲主要论文及原始图表](<https://arxiv.org/html/2610.07599>)
2. [LUCID 作者项目主页、交互式实验演示和代码入口](<https://junwon.me/LatentDisturbance/>)
3. [LUCID 公开模型权重与 Checkpoints](<https://huggingface.co/junwon-seo/LatentDisturbance>)
4. Tamar et al. *Policy Gradient for Coherent Risk Measures*\. NeurIPS, 2015. [风险敏感强化学习](<https://arxiv.org/abs/1502.03919>)
5. Angelopoulos &amp; Bates. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*\. 2021. [Conformal Prediction 基础](<https://arxiv.org/abs/2107.07511>)
6. Huang, Moore &amp; Chen. *Online Sim-to-Real Adaptation via Closed-Loop System Modeling*\. arXiv, 2026-09-24. [延伸阅读：部署后在线动力学适应](<https://arxiv.org/abs/2609.28878>)

---

**一句话总结：** 鲁棒世界模型不应只预测最可能的未来，也不能随意想象最坏情况；它需要构造有数据支持的不确定性集合，并在其中寻找合理的不利状态转移，让机器人选择对隐藏动力学变化更不敏感的动作。
