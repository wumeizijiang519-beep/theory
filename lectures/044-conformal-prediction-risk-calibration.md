# 第044讲｜共形预测（Conformal Prediction）与机器人风险校准：怎样让 VLA 和世界模型知道自己的预测有多可靠？

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 26 日

难度 ★★★★★  建议学习 25–30 分钟  前置：概率统计、世界模型、MPC、VLA、Action Chunking

上一讲研究双臂协同控制，讲解如何利用运动学约束修正 VLA 生成的不合理动作。今天进一步解决一个具身智能领域非常值得关注的问题：

**当世界模型预测某个动作可以成功执行时，我们究竟有多大把握相信它？**

例如，世界模型预测机械臂执行下一段动作后，与障碍物仍有 30 mm 的距离。但模型实际上存在 5–20 mm 的预测误差，那么控制器应该怎样判断这个动作能否执行？

传统做法往往是手工设置一个阈值。更加严谨的做法则是利用真实历史数据，为预测结果构建具有统计覆盖保证的不确定性区间。

今天学习的 Conformal Prediction（CP，共形预测）正是这样一种技术。

它尤其适合已经训练完成、不希望重新修改主干网络的 VLA、Diffusion Policy、WAM 和 JEPA 世界模型。

## 一、理论起源、学术派系与人物关系网

### 1.1 从统计学习到机器人可靠性

| 时间 | 代表研究 | 理论贡献 |
|--------|--------|--------|
| 1999 | Saunders、Gammerman、Vovk | 带有置信度的预测与早期共形推断 |
| 2002 | Papadopoulos 等 | Inductive Conformal Prediction，降低校准计算成本 |
| 2005 | Vovk、Gammerman、Shafer | 系统建立共形预测理论体系 |
| 2019 | Romano、Patterson、Candès | 将分位数回归与共形校准结合 |
| 2023–2024 | Angelopoulos、Bates 等 | 推动现代深度学习不确定性校准与风险控制 |
| 2026 | CaPTURe、SentryVLA、MA-ICP | 接触感知、VLA 动作筛选及多机器人闭环校准 |

2005 年出版的 Algorithmic Learning in a Random World 是这一理论的重要奠基著作。2008 年，Shafer 和 Vovk 又在 JMLR 发表系统性教程。

### 1.2 现代机器人研究中的关键学术关系

![原讲义教学示意图 1](assets/044/diagram-1.svg)

根据经典著作、Michigan 官方实验室资料及研究者个人履历绘制。

**Dmitry Berenson** 是密歇根大学 Autonomous Robotic Manipulation Lab（ARM Lab）的负责人。他在 CMU 攻读博士期间由 Siddhartha Srinivasa 和 James Kuffner 指导，之后在 UC Berkeley 与 Ken Goldberg、Pieter Abbeel 开展博士后研究。这条人才流动路线将机器人运动规划、操作与机器学习连接起来。

**Luís Marques** 在个人学术主页明确确认，Berenson 是其博士导师。他主要研究不确定性下的机器人决策与安全控制，是本讲 CaPTURe 的共同第一作者。

**Dimitra Panagou** 同样任职于 Michigan Robotics，但更侧重非线性控制、多智能体协作与安全自主系统。其官方学生名单包含 Daniel Cherenson，两人共同发表了 2026 年 11 月 21 日的 MA-ICP 研究。

值得注意的是，同一所大学内形成了两条不同的研究路线：Berenson 团队研究如何为复杂接触和运动规划建立可信预测区域；Panagou 团队则进一步研究当风险校准改变控制器本身时，原来的统计保证能否继续成立。

这不是两个互相排斥的学术派系，而是统计学习与经典机器人控制结合的两种方法论。

---

## 二、实际工程问题：预测准确与预测可靠有什么区别？

假设一个世界模型预测机器人未来的末端位置。

我们测试两个模型：

| 模型 | 平均位置误差 | 偶发最大误差 |
|--------|--------|--------|
| Model A | 3 mm | 35 mm |
| Model B | 5 mm | 12 mm |

教学构造数据，并非真实论文实验结果。

如果只看 Mean Prediction Error，Model A 更好。

但是对于精密插接任务，偶尔发生的 35 mm 错误可能比平均 5 mm 误差更加危险。

世界模型需要回答的不只是：

$$
\hat y=f_\theta(x)
$$

还应该回答：

$$
y\in\mathcal C_\alpha(x)
$$

其中：

- $x$：当前机器人观测、关节状态与候选动作。
- $\hat y$：模型预测的未来状态。
- $y$：实际执行后测量到的状态。
- $\mathcal C_\alpha(x)$：经过校准的预测区域。
- $\alpha$：允许的统计未覆盖率。

例如设置 $\alpha=0.1$，希望预测区域能够以至少 90% 的边际概率覆盖未来真实状态。

点预测与区间预测的区别

模型预测

真实状态

预测未覆盖

教学示意。共形预测关注的是预测区域能否以指定概率覆盖真实结果，而不是保证点预测始终准确。

这也是共形预测与传统世界模型训练的区别：它不一定让原来的模型更准确，而是使模型的误差范围更加可量化。

---

## 三、核心理论一：Split Conformal Prediction

这是最容易应用于现有 VLA 和世界模型的共形预测形式。

### 3.1 第一步：划分数据

将机器人数据按用途划分：

$$
\mathcal D=
\mathcal D_{\mathrm{train}}
\cup\mathcal D_{\mathrm{cal}}
\cup\mathcal D_{\mathrm{test}}
$$

| 数据集 | 工程用途 |
|--------|--------|
| Training Set | 训练 VLA、世界模型或误差预测器 |
| Calibration Set | 估计模型预测误差的统计阈值 |
| Test Set | 独立检查覆盖率、任务成功率和控制性能 |

对于机器人时序数据，最好按照完整 Episode 划分，而不是将同一个 Episode 的相邻帧随机分给训练集与测试集。

否则，连续图像和动作高度相似，可能导致明显的数据泄漏。

### 3.2 第二步：计算 Nonconformity Score

Nonconformity Score（非一致性分数）衡量真实结果与预测结果之间的不匹配程度。

对于末端位置预测，可以定义：

$$
\boxed{
s_i=\|p_i-\hat p_i\|_2
}
$$

其中：

- $p_i$：真实机械臂末端位置，通过 FK 或外部定位测得。
- $\hat p_i$：世界模型预测的位置。
- $s_i$：预测误差，单位 m 或 mm。

假设有 99 个独立校准样本，得到：

$$
s_1,s_2,\ldots,s_{99}
$$

将这些误差从小到大排列：

$$
s_{(1)}\leq s_{(2)}\leq\cdots\leq s_{(99)}
$$

### 3.3 第三步：计算共形阈值

给定允许的未覆盖率 $\alpha$，计算排序索引：

$$
\boxed{
k=\left\lceil(n+1)(1-\alpha)\right\rceil
}
$$

并取：

$$
\boxed{
\hat q_\alpha=s_{(k)}
}
$$

当 $k>n$ 时，标准保守处理是令阈值为无穷大，意味着当前数据量不足以提供所要求的非平凡覆盖保证。

例如：

$$
n=99,\qquad \alpha=0.1
$$

则：

$$
k=\lceil100\times0.9\rceil=90
$$

假设第 90 小的预测误差为：

$$
s_{(90)}=8\ \mathrm{mm}
$$

那么我们就获得了半径为 8 mm 的预测区域。

### 3.4 第四步：建立预测集合

对于新的世界模型预测 $\hat p_{\mathrm{new}}$：

$$
\boxed{
\mathcal C_\alpha(x)
=
\left\{
p:\|p-\hat p_{\mathrm{new}}\|_2
\leq\hat q_\alpha
\right\}
}
$$

在三维位置空间中，这是一个以模型预测位置为中心、半径为 $\hat q_\alpha$ 的球形区域。

在校准样本与新样本满足交换性（Exchangeability）的条件下：

$$
\boxed{
P\left(
p_{\mathrm{new}}\in\mathcal C_\alpha(x)
\right)\geq1-\alpha
}
$$

这就是经典 Split CP 的有限样本边际覆盖保证。

---

## 四、为什么这个统计保证能够成立？

核心数学其实并不复杂。

假设 99 个校准误差和未来第 100 个误差是可交换的，且暂不考虑误差并列。

那么未来误差在这 100 个误差中的排序位置具有均匀分布。

例如我们选择第 90 个排序位置作为边界，未来误差落在前 90 个位置中的概率为：

$$
\frac{90}{100}=0.9
$$

一般化后：

$$
P(s_{\mathrm{new}}\leq s_{(k)})
=
\frac{k}{n+1}
\geq1-\alpha
$$

存在并列分数时，通常得到保守的覆盖结果。

这就是共形预测不需要假设误差服从高斯分布的原因：它主要利用误差的排序关系，而不是拟合一个指定的概率密度。

### 4.1 交互实验：校准样本数量与风险水平

校准样本数量

> **Slider**
>
> Current value unavailable.
>
> **Range:** 9 to 999
>
> **Step:** 10

允许未覆盖率 α

- 20%
- 10%
- 5%
- 1%
Current selection unavailable.

---

目标覆盖率

# %

排序索引 k

有限样本覆盖下界

# %

阈值状态

尝试将样本数降到 9，再将目标覆盖率提高到 99%，就会发现数据量不足以建立非平凡的有限预测区间。

工程上，一个非常重要的结论是：**你不能只使用十几次机器人测试，就声称建立了非常可靠的 99% 或 99.9% 风险保证。**

即使达到数学上的最低样本量，也不意味着阈值估计已经足够稳定。

---

## 五、怎样利用共形预测筛选机器人动作？

假设机器人当前准备将一个物体移动到插孔附近。

世界模型预测：

$$
\hat d=30\ \mathrm{mm}
$$

其中 $d$ 表示机械臂与非目标障碍物之间的间隙。

设校准得到的距离预测误差上界为：

$$
\hat q=8\ \mathrm{mm}
$$

那么保守估计下的最小间隙为：

$$
\boxed{
d_{\mathrm{lower}}=\hat d-\hat q
}
$$

代入：

$$
d_{\mathrm{lower}}=30-8=22\ \mathrm{mm}
$$

如果任务要求障碍间隙至少为 20 mm，那么该候选动作能够通过这项预测约束检查。

相反，如果世界模型预测距离为 25 mm：

$$
d_{\mathrm{lower}}=25-8=17\ \mathrm{mm}
$$

此时就需要考虑拒绝当前动作、调整轨迹或重新规划。

### 交互实验：不确定性如何改变动作选择？

预测障碍间隙 **mm**

> **Slider**
>
> Current value unavailable.
>
> **Range:** 10 to 55
>
> **Step:** 1

校准误差裕度 **mm**

> **Slider**
>
> Current value unavailable.
>
> **Range:** 1 to 20
>
> **Step:** 1

保守间隙估计

# mm

预测约束检查

教学示意，假设校准误差可以直接作为对应距离的有效裕度。这不是对实际机器人的碰撞安全认证。

严格来说，如果共形区间是在某一固定采样策略下校准的，之后利用它反复筛选候选动作，可能改变实际执行动作的分布。这时原来的覆盖保证不能直接照搬。

这一点将在后面的 MA-ICP 论文中进一步讨论。

---

## 六、核心理论二：为什么固定误差阈值还不够？

不同机器人状态的预测难度明显不同。

例如机械臂在自由空间移动时，运动规律相对简单。但发生摩擦、接触、遮挡后，世界模型的预测误差可能快速增加。



| phase | 实际预测误差 | 固定阈值 | 阶段自适应阈值 |
| --- | --- | --- | --- |
| 接近1 | 2 mm | 8 mm | 4 mm |
| 接近2 | 3 mm | 8 mm | 4 mm |
| 接触1 | 10 mm | 8 mm | 13 mm |
| 接触2 | 12 mm | 8 mm | 14 mm |
| 插入1 | 6 mm | 8 mm | 9 mm |
| 插入2 | 7 mm | 8 mm | 9 mm |
| 完成 | 2 mm | 8 mm | 4 mm |



教学构造数据，用于说明机器人不同操作阶段可能具有不同误差分布，不代表所有接触任务都会出现相同趋势。

如果始终使用 8 mm 作为预测阈值，就可能在自由空间中过于保守，而在接触阶段又不够保守。

### 6.1 Normalized Conformal Prediction

可以让模型额外预测当前状态的不确定性尺度：

$$
\sigma_\theta(x)>0
$$

再将非一致性分数修改为：

$$
\boxed{
s_i=
\frac{\|y_i-\hat y_i\|}
{\sigma_\theta(x_i)+\varepsilon}
}
$$

通过校准得到无量纲阈值 $q_\alpha$。

部署时，预测区域半径变为：

$$
\boxed{
r_\alpha(x)
=
q_\alpha\big(\sigma_\theta(x)+\varepsilon\big)
}
$$

例如：

$$
q_\alpha=1.8
$$

自由空间的不确定性尺度：

$$
\sigma_{\mathrm{free}}=2\ \mathrm{mm}
$$

则：

$$
r_{\mathrm{free}}\approx3.6\ \mathrm{mm}
$$

接触阶段：

$$
\sigma_{\mathrm{contact}}=6\ \mathrm{mm}
$$

则：

$$
r_{\mathrm{contact}}\approx10.8\ \mathrm{mm}
$$

忽略很小的数值稳定项后，两个阶段的预测半径相差三倍。

工程上，这个 $\sigma_\theta(x)$ 可以由一个小型 Uncertainty Head 输出，也可以由模型集成、多候选采样方差等方式构造。

**模型负责学习哪里容易出错，共形校准负责检验预测出来的误差尺度是否足够。**

但即使使用自适应尺度，普通 Split CP 仍主要提供边际覆盖保证，不自动保证每个任务阶段都具有相同覆盖率。

---

## 七、最新论文案例一：CaPTURe——接触感知的共形预测

2026 年 8 月 10 日预印本 · 9 月 2–4 日 COPA 2026 · University of Michigan

**[Particle-Based Conformal Prediction for Contact-Aware Uncertainty Calibration in Stratified Configuration Spaces](<https://proceedings.mlr.press/v329/marques26a.html>)**

作者：Luís Marques、Kristian Popov、Dmitry Berenson。

这篇论文进一步研究一个非常有工程价值的问题：**机器人的预测不确定性不一定是一个球形或椭球形区域。**

### 7.1 为什么接触会改变不确定性的几何结构？

例如一个圆柱插销靠近插孔。

在自由空间中，插销可能同时沿水平、竖直和旋转方向发生误差。

但当它贴住刚性孔壁后，部分运动方向受到物理约束，不确定性可能主要沿接触表面展开。

教学自绘的二维简化示意。真实接触构型空间可能具有多个不同维数的子空间，以及不连续、多峰的状态分布。

如果仍然使用统一的球形预测区域，就可能包含物理上不可能出现的穿透状态，或者无法准确表达沿接触面方向的预测误差。

### 7.2 CaPTURe 的核心方法

作者让动力学模型生成多个未来构型粒子：

$$
\hat c^{(1)},\ldots,\hat c^{(L)}
$$

然后利用真实未来构型与预测粒子之间的近邻距离构造非一致性分数。

一种直观表达是：

$$
\boxed{
s(c)=d_{k\mathrm{NN}}
\left(c,\{\hat c^{(1)},\ldots,\hat c^{(L)}\}\right)
}
$$

也就是计算真实状态与第 $k$ 个最近预测粒子的距离。

论文进一步按照当前状态、动作及候选未来接触子空间进行分组校准。在部署阶段，对不同可行接触子空间构造预测区域并取并集，从而表达复杂的接触不确定性。

作者的原始方法图值得直接查看：

[离线校准原始架构图](<https://um-arm-lab.github.io/capture/paper_figures/offline_calibration_dark_arxiv_v1.svg?v=20260816-vector-palette-v2>) · [预测区域构造原图](<https://um-arm-lab.github.io/capture/paper_figures/diagram_region_construction_dark_arxiv_v1.svg?v=20260816-vector-palette-v2>)

来源：CaPTURe 作者官方项目页。原始 SVG 已定位，但本次无法可靠内嵌其图像，故保留原图链接，不使用其他论文图片替代。

### 7.3 实验：不同的不确定性建模能带来多大收益？

Franka Panda 精密插接仿真实验



| method | 插接成功率 |
| --- | --- |
| ParticleNoCP | 14% |
| PCP | 48% |
| LUCCa | 48% |
| 无接触子空间标签 | 48% |
| CaPTURe | 78% |



最强对照

# 48%

CaPTURe

# 78%

依据作者官方项目结果重绘。每种方法使用 50 个可行初始构型，在 75 个控制步内完成插入才计为成功。

相比最强对照，CaPTURe 提高了 30 个百分点。

另一个弹珠迷宫控制任务也获得了较明显收益：

| 方法 | 迷宫成功率 |
|--------|--------|
| 不使用 CP | 72.8% |
| 普通 Particle CP | 70.6% |
| LUCCa | 51.7% |
| 不使用接触子空间标签 | 76.1% |
| CaPTURe | **91.1%** |

每种方法使用 180 次测试。

最值得注意的现象是，普通 PCP 在迷宫任务中甚至没有超过不使用 CP 的版本。

这意味着**仅仅增加一个不确定性模块，并不一定能改善规划结果**。校准区域的几何结构和实际物理运动约束同样重要。

论文目前主要验证仿真规划任务，不能直接将 78% 的插接成功率解释为真实机械臂结果。

---

## 八、最新论文案例二：SentryVLA——不重新训练 VLA，能不能提高执行可靠性？

CoRL 2026 · 2026 年 4 月预印本 · University of Texas at Arlington

**[SentryVLA: Uncertainty-Guided Action Selection and State Monitoring for Vision-Language-Action Robotic Control](<https://robotic-vision-lab.github.io/sentryvla/>)**

作者：Zongyao Lyu、Lingling Chen、William J. Beksi。

这篇论文虽然预印本首发早于最近三个月，但已经进入 CoRL 2026，且与冻结 VLA 的工程应用高度相关，因此作为本讲的补充案例。

### 8.1 作者原始架构图

## SentryVLA 原始架构图

App source (HTML and JavaScript)

![SentryVLA original architecture combining conformalized quantile regression action selection and state Mahalanobis distance anomaly detection](<https://robotic-vision-lab.github.io/sentryvla/static/images/architecture.png>)

来源：SentryVLA 作者官方项目页 Architecture。[查看原始高清图](<https://robotic-vision-lab.github.io/sentryvla/static/images/architecture.png>)。

SentryVLA 主要包含两个不同功能：

**动作生成层：** 对多个候选 Action Chunk 进行可靠性排序。

**状态监测层：** 通过 latent state 的 Mahalanobis Distance 检测执行环境是否异常。

它没有要求重新训练原始 VLA 主干，而是在冻结模型外增加可靠性评估模块。

### 8.2 Conformalized Quantile Regression 如何筛选动作？

假设冻结的 VLA 通过不同随机噪声生成四个候选动作块：

$$
A_1,A_2,A_3,A_4
$$

训练一个轻量误差预测器：

$$
\hat d_\tau=f_\phi(o,A)
$$

输出候选动作与参考专家行为之间的高分位偏差。

利用独立校准数据得到：

$$
s_i=d_i-\hat d_\tau(x_i)
$$

计算共形修正量 $q_\alpha$，最终获得单侧偏差上界：

$$
\boxed{
U(x)=\hat d_\tau(x)+q_\alpha
}
$$

然后选择上界较低的候选动作：

$$
\boxed{
A^*=\arg\min_{A_j}U(o,A_j)
}
$$

这种做法与直接最大化 Critic 的思想不同。它并不宣称哪个动作具有最高任务回报，而是判断哪个候选动作的预测偏差更加可控。

### 8.3 一个具体的工程算例

| 候选动作块 | 预测高分位偏差 | 校准修正量 | 校准后上界 |
|--------|--------|--------|--------|
| $A_1$ | 4 mm | 2 mm | 6 mm |
| $A_2$ | 8 mm | 2 mm | 10 mm |
| $A_3$ | 3 mm | 2 mm | **5 mm** |
| $A_4$ | 6 mm | 2 mm | 8 mm |

教学算例，非 SentryVLA 实测数据。若所有候选使用相同修正量，校准不会改变候选排序，主要作用是给偏差增加统计意义上的上界。

此时会优先选择 $A_3$。

但还需要注意，如果专家本身存在多种有效操作方式，与单条专家轨迹偏差较大的动作也可能成功。因此，**专家动作偏差不能直接当作失败概率**。

作者项目页报告仿真与真实机器人实验支持动作筛选和异常状态监测的价值，但本期未取得完整的可核对性能表，因此不填入未经核实的成功率提升数字。

---

## 九、最新论文案例三：MA-ICP——校准改变了控制策略怎么办？

2026 年 11 月 21 日首发 · University of Michigan

**[Distributed Interactive Conformal Prediction for Multi-Agent Systems](<https://arxiv.org/abs/2611.29037>)**

作者：Daniel M. Cherenson、Dimitra Panagou。

这篇论文发表距今天仅五天，研究的是共形预测进入真实控制闭环后非常关键的理论困难。

### 9.1 为什么校准之后原来的数据分布可能失效？

假设原始 VLA 以较快速度搬运物体。

通过这些历史轨迹校准，得到误差裕度：

$$
r_{\mathrm{old}}=5\ \mathrm{mm}
$$

随后控制器为了避免误差风险，降低速度、改变运动路径并增加重规划次数。

这时机器人执行的已经不是原来的行为策略。

因此可能出现：

$$
P_{\mathrm{cal}}(s,a)
\neq
P_{\mathrm{deploy}}(s,a)
$$

也就是说，原来的校准数据与新的部署数据不再满足相同的交换性条件。

更麻烦的是，多机器人系统中一条机械臂改变自己的动作，另一条机械臂的运动及接触力也会随之改变。

所以不能简单认为每台机器人拥有相互独立的预测误差。

### 9.2 MA-ICP 的基本解决思想

**当前控制裕度 $r_j$**

**收集完整机器人协作任务**

允许任务内部多个机器人相互依赖

**Mission-Level Calibration**

在任务层面计算误差分数与分位数

**Sensitivity Bound**

估计修改裕度后，预测误差最多改变多少

**更新控制裕度 $r_{j+1}$**

随后进入下一轮数据采集与校准

依据 MA-ICP 原论文的方法思想绘制的教学流程图。

如果能够建立一种有效的敏感性上界：

$$
\boxed{
S(r_{\mathrm{new}})
\leq
S(r_{\mathrm{old}})
+
\kappa\|r_{\mathrm{new}}-r_{\mathrm{old}}\|
}
$$

那么就可以对控制器参数变化造成的误差分布变化进行补偿。

这里的 $\kappa$ 不是任意经验参数。它需要来自有效的系统动力学、控制律和误差敏感性分析。

论文进一步针对不同机器人类别计算任务级分数，并使用分布式通信完成校准。

### 9.3 作者原始实验图：敏感性上界是否有效？

## MA\-ICP · Figure 4

App source (HTML and JavaScript)

![Figure 4 showing empirical score sensitivities for light-lift and heavy-lift UAVs compared to analytical upper bounds](<https://arxiv.org/html/2611.29037v1/kappa.png>)

作者原始 Figure 4。[原图](<https://arxiv.org/html/2611.29037v1/kappa.png>)。散点和曲线代表实验敏感性，虚线是解析上界。该实验中实测值低于相应理论上界。

### 9.4 多无人机协作搬运实验

作者在仿真中设置六台无人机，包括三台轻载和三台重载无人机。

| 指标 | 无鲁棒裕度 | MA-ICP |
|--------|--------|--------|
| 轻载组裕度 | 0 N | 0.159 N |
| 重载组裕度 | 0 N | 1.481 N |
| 轻载组任务级误差覆盖率 | 0% | 99.93% |
| 重载组任务级误差覆盖率 | 0% | 96.11% |
| 平均最大位置误差 | 0.1053 m | 0.0769 m |
| 平均机器人 RMS 误差 | 0.0527 m | 0.0557 m |

数据来自论文 Table I，属于协作载荷分配仿真实验。误差覆盖率不是任务成功率；无鲁棒裕度时的零覆盖也不代表所有机器人任务均失败。

可以看到，引入校准裕度减少了平均最大位置误差，但平均 RMS 误差略有增加。

这反映出机器人鲁棒控制中的常见权衡：减少极端误差，有时需要牺牲部分平均性能。

论文的理论保证依赖条件独立采样、有效的敏感性界及可行性等假设，不能无条件迁移到任意深度 VLA。

---

## 十、三篇论文代表的研究路线有什么不同？

| 维度 | CaPTURe | SentryVLA | MA-ICP |
|--------|--------|--------|--------|
| 主要问题 | 接触条件下的预测区域 | VLA 动作可靠性 | 闭环校准引起的分布变化 |
| 校准对象 | 未来机器人构型 | 动作偏差 | 多机器人任务级误差 |
| 核心技术 | Particle CP、分组校准 | CQR、异常检测 | 交互式 CP、敏感性分析 |
| 应用 | 接触运动规划 | 冻结 VLA | 多机器人协同控制 |
| 主要限制 | 依赖接触几何信息 | 偏差与任务价值未必一致 | 需要有效系统敏感性界 |

三者分别对应机器人的三个问题：

预测可能在哪里发生？

哪个候选动作值得优先执行？

改变动作决策后，原来的风险估计还可信吗？

它们不是同一 Benchmark 上互相竞争的方法，但可以形成一个完整的可靠性研究体系。

---

## 十一、非常重要：单步 95% 覆盖率不等于整个 Episode 有 95% 保证

这是共形预测应用于长时序机器人时最容易出现的理论错误之一。

假设世界模型每一步的预测覆盖率都是 95%。

如果一个任务持续 20 步，并且额外假设这些覆盖事件相互独立，则全部 20 步均被覆盖的概率为：

$$
\boxed{
P_{\mathrm{all}}=0.95^{20}
}
$$

结果只有约 35.8%。



| step | 单步覆盖率 95% | 单步覆盖率 99% |
| --- | --- | --- |
| 1 | 95% | 99% |
| 5 | 77.38% | 95.1% |
| 10 | 59.87% | 90.44% |
| 20 | 35.85% | 81.79% |
| 50 | 7.69% | 60.5% |
| 100 | 0.59% | 36.6% |



教学计算，假设各步覆盖事件独立且具有固定概率。真实机器人连续状态高度相关，因此不能将这条曲线直接视为真实任务失败率。

在不知道时间相关性的情况下，可以利用 Union Bound（并集界）：

$$
P(\text{至少一次未覆盖})
\leq
\sum_{t=1}^{H}\alpha_t
$$

但是当任务很长时，这可能非常保守。

### 11.1 更直接的方式：Episode-Level Conformal Prediction

对于第 $i$ 个完整 Episode，定义：

$$
\boxed{
S_i=
\max_{t\in\{1,\ldots,T_i\}}
\|y_{i,t}-\hat y_{i,t}\|
}
$$

也就是不再将每一帧作为独立校准样本，而是将整个 Episode 中的最大预测误差作为一个样本。

然后按照前面讲过的共形分位数公式进行校准。

只要校准 Episode 与新测试 Episode 满足交换性，就可以针对整个 Episode 的同时覆盖事件建立保证，而不要求 Episode 内部各帧相互独立。

这条思路对于 Action Chunk Verification、长时序 Memory、机器人任务监测非常有价值。

代价是 Episode 越长，最大误差通常越大，最终得到的校准区域可能相当宽。因此仍需要研究更加有效的阶段条件或时域归一化方法。

---

## 十二、工程实现：用 NumPy 为世界模型校准误差

下面实现一个最小 Split CP 模块。

它不需要修改现有 VLA 或世界模型的训练代码。

```python
import numpy as np

def conformal_quantile(scores, alpha=0.1):
    scores = np.asarray(scores, dtype=float)

    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    if scores.size == 0:
        raise ValueError("Empty calibration set")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid calibration scores")

    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))

    if k > n:
        return np.inf

    return np.partition(scores, k - 1)[k - 1]

# 世界模型的预测位置：[N, 3]，单位 m
pred = predicted_positions

# 真实机器人测量位置：[N, 3]，单位 m
true = measured_positions

scores = np.linalg.norm(
    true - pred, axis=-1
)

q = conformal_quantile(scores, alpha=0.1)

print("Calibration radius:", q * 1000, "mm")
```

### 12.1 怎样用于 Action Chunk？

假设世界模型一次预测未来 10 步：

```python
pred.shape == (N, 10, 3)
true.shape == (N, 10, 3)
```

可以先计算每一步的预测误差，再获得整个动作块的最大误差：

```python
step_errors = np.linalg.norm(
    true - pred, axis=-1
)

# 每个动作块的最大误差
chunk_scores = step_errors.max(axis=1)

q_chunk = conformal_quantile(
    chunk_scores,
    alpha=0.1
)
```

这里需要注意，如果这些动作块来自同一个 Episode 的重叠窗口，就不能简单假定每个动作块都是独立校准样本。

更加严格的做法是以完整 Episode 为单位进行校准，或者明确设计满足所需统计条件的采样协议。

---

## 十三、与你已有世界模型研究的联系

在 PGWM 一类动作块逐步验证机制中，一个核心问题是如何决定预测误差大到什么程度时，应该截断当前动作块并重新规划。

通常可以写成：

$$
e_{t,k}
=
\|\hat z_{t+k}-z_{t+k}\|
$$

然后设置：

$$
e_{t,k}>\tau
\Rightarrow
\text{重新规划}
$$

或者使用相对误差阈值。

今天的共形预测提供了一种新的研究视角：不再完全依赖经验选择 $\tau$，而是利用部署策略产生的历史轨迹，对不同动作时域或接触阶段的正常预测残差进行统计校准。

Conformal-Calibrated Action Chunk Verification

**冻结 VLA 生成动作块**

**JEPA / WAM**

预测未来 latent 状态

**CP Calibrator**

根据历史 rollout 建立误差阈值

**执行一步并计算实际预测残差**

**误差在校准范围内**

继续执行

**误差超出校准范围**

进一步检查或重规划

本讲提出的研究性架构，并非已经验证的 PGWM 改进算法。

### 13.1 可能的科研增量

一个可以进一步研究的分数是：

$$
s_{i,k}
=
\frac{
\|\hat z_{i,k}-z_{i,k}\|
}{
\|\hat z_{i,1}-z_{i,1}\|+\varepsilon
}
$$

然后对校准轨迹中不同执行步的相对误差进行统计分析。

甚至可以构造 Chunk-Level Score：

$$
S_i=\max_{k=2,\ldots,H}s_{i,k}
$$

由此获得整个动作块的校准阈值。

不过这里必须重点注意三个问题。

**第一，首步误差过小。** 分母接近零时，相对误差可能被放大，必须设置合理稳定项并检验尺度敏感性。

**第二，首步误差过大。** 如果第一步预测已经严重失真，那么之后的相对误差可能显得不大，从而掩盖真正的异常。

**第三，预测误差与任务失败不等价。** 即使世界模型准确预测机器人会撞到障碍物，预测残差也可以为零。因此，预测一致性与物理风险仍应分开建模。

共形预测能够帮助校准异常检测阈值，但不能单独证明异常检测一定改善最终任务回报。

这恰恰是适合科研实验继续探索的地方。

---

## 十四、科研实验设计

建议将研究问题明确划分为三个层次：统计校准是否成立、异常检测是否有效，以及干预是否真的改善控制表现。

| 实验组 | 方法 | 研究目的 |
|--------|--------|--------|
| A | 固定长度 Action Chunk | 原始执行基线 |
| B | 固定误差阈值 | 普通预测验证 |
| C | 首步相对误差阈值 | 自适应参考机制 |
| D | Split CP 阈值 | 有限样本校准收益 |
| E | 阶段条件 CP | 接触阶段自适应收益 |
| F | Episode-Level CP | 长时序同时覆盖能力 |

### 14.1 实验一：覆盖率是否真的达到目标？

假设设置 90% 的目标覆盖率，分别测量自由空间、初次接触、稳定抓取、插接及释放阶段的实际覆盖率。

经验覆盖率为：

$$
\boxed{
\widehat{\mathrm{Coverage}}
=
\frac1N
\sum_{i=1}^{N}
\mathbf1[y_i\in\mathcal C_\alpha(x_i)]
}
$$

但不要只报告整体覆盖率。

例如整体达到 90%，而最困难的接触阶段只有 60%，仍然说明系统存在重要工程缺陷。

### 14.2 实验二：阈值触发是否有用？

需要区分：

| 事件 | 实际含义 |
|--------|--------|
| True Positive | 触发后确认原动作存在有意义的异常 |
| False Positive | 正常动作被不必要截断 |
| False Negative | 未触发，但发生需要干预的问题 |
| Successful Recovery | 干预后任务恢复 |

其中，判断某次干预是否真正避免失败，最好在仿真中使用相同状态分别进行“继续执行”和“立即重规划”的配对实验。

不能只根据最终成功就认定之前所有干预都是必要的。

### 14.3 实验三：覆盖率与执行效率之间的权衡


| coverage | 干预率 | 失败率 |
| --- | --- | --- |
| 80% | 20% | 12% |
| 85% | 15% | 13% |
| 90% | 10% | 16% |
| 95% | 5% | 20% |
| 99% | 1% | 26% |



假设超出共形误差阈值便触发重规划的教学性示意，不是实际实验数据。目标覆盖率越高，误差接受范围通常越宽，异常触发可能越少。真实失败率变化必须通过实验验证。

特别注意这里的反直觉现象：

**如果共形预测用于异常检测，覆盖率要求越高，阈值往往越宽松；如果用于保守安全规划，预测区域越宽，规划限制反而可能越严格。**

所以不能脱离具体使用方式，直接断言覆盖率越高越安全。

最终实验应该同时报告任务成功率、实际覆盖率、预测区域大小、错误干预率、重规划次数、真实恢复成功率、推理开销以及端到端执行时间。

---

## 十五、常见误区与理论边界

| 常见误区 | 正确理解 |
|--------|--------|
| CP 不需要任何假设 | 经典保证依赖交换性等统计条件 |
| 95% 覆盖率等于 95% 成功率 | 覆盖事件与任务成功事件不同 |
| 每个状态都有 95% 的覆盖保证 | 普通 Split CP 主要提供边际覆盖 |
| CP 能自动解决 OOD | 分布发生变化后原有保证可能失效 |
| 每一帧都能作为独立校准样本 | 机器人连续帧具有明显时间相关性 |
| 校准后模型预测会更准确 | CP 主要调整预测区域，不必改变点预测 |
| 对每个候选动作分别校准即可保证最终选择 | 候选筛选可能改变被执行动作的分布 |

其中最后一项，对于利用世界模型做 Best-of-N Action Sampling、Critic Guidance 或 VLA 多候选动作筛选的研究尤其重要。

---

## 十六、课后思考题

**第 1 题：共形分位数**

拥有 49 个校准 Episode，希望建立 90% 的预测覆盖保证。应该选择从小到大排列后的第几个误差分数？

第 44 个

第 45 个

第 46 个

第 49 个

---

**第 2 题：机器人时序风险**

一个世界模型具有 95% 的单步边际覆盖率，能否直接声称 100 步机器人任务拥有 95% 的全轨迹覆盖率？

可以，因为每一步都经过校准

不可以，需要专门处理联合覆盖与时间相关性

**第 3 题：科研开放题**

假设已经拥有一个冻结的 $\pi_{0.5}$、一个 JEPA 世界模型和 500 条部署策略 rollout。

请设计一个基于共形预测的动作块验证器，明确训练、校准、测试数据如何划分，如何分别处理接触阶段和非接触阶段的误差，以及如何通过配对实验验证超阈值后的重新规划是否真正有益。

---

## 十七、参考文献与原始资料

| 论文或著作 | 建议阅读重点 |
|--------|--------|
| Vovk et al., 2005. [Algorithmic Learning in a Random World](<https://doi.org/10.1007/b106715>) | 共形预测理论基础 |
| Shafer &amp; Vovk, JMLR 2008. [A Tutorial on Conformal Prediction](<https://www.jmlr.org/papers/v9/shafer08a.html>) | 统计覆盖保证 |
| Angelopoulos &amp; Bates, 2023. [Conformal Prediction: A Gentle Introduction](<https://arxiv.org/abs/2107.07511>) | 现代工程实现，优先精读 |
| Angelopoulos et al., ICLR 2024. [Conformal Risk Control](<https://arxiv.org/abs/2208.02814>) | 从覆盖率扩展到风险函数 |
| Marques et al., COPA 2026. [CaPTURe](<https://proceedings.mlr.press/v329/marques26a.html>) · [项目主页](<https://um-arm-lab.github.io/capture/>) | 接触感知的不确定性建模 |
| Lyu et al., CoRL 2026. [SentryVLA](<https://robotic-vision-lab.github.io/sentryvla/>) | 冻结 VLA 可靠性评估 |
| Cherenson &amp; Panagou, 2026-11-21. [MA-ICP](<https://arxiv.org/abs/2611.29037>) | 闭环分布变化及协作风险校准 |

建议本期优先精读 Angelopoulos 与 Bates 的教程、SentryVLA 的动作校准机制，以及 MA-ICP 关于交互式分布变化的理论分析。这三项最容易与当前 VLA、世界模型和长时序控制研究建立联系。

---

**一句话总结：** 共形预测的核心价值不是让机器人模型永远预测正确，而是利用独立的历史数据为预测误差建立具有明确统计意义的边界；对于现代具身智能，真正有价值的研究是让这些边界能够适应接触模式、动作时域和闭环策略变化，并转化为合理的控制决策。

延伸阅读：[第049讲｜共形预测与世界模型校准](049-conformal-world-model-calibration.md)。第 049 讲沿用分割共形校准机制，换用世界模型案例。
