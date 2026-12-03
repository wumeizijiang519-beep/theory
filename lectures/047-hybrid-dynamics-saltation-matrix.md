# 第047讲｜混合动力学（Hybrid Dynamics）与 Saltation Matrix：机器人如何跨越接触状态突变，实现可靠的物理预测与控制？

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 29 日

难度 ★★★★★  建议学习 25–30 分钟  前置：Jacobian、刚体动力学、摩擦锥、MPC、世界模型、概率统计

前几讲分别学习了柔顺控制、抓取稳定性、双臂协同、风险校准和奖励学习。今天回到一个决定机器人世界模型能否准确理解物理环境的基础问题：

**为什么机械臂在自由空间中的运动很容易预测，但一旦接触物体，预测误差就可能突然增大？**

例如，机械臂执行推物体任务时：

- 尚未接触物体，机械臂运动不会直接推动物体。
- 刚刚接触物体，系统产生接触力甚至冲量。
- 持续推动时，物体可能保持黏着接触。
- 超过摩擦极限后，接触又可能转为滑动。
- 机械臂离开时，物体重新进入自由运动状态。

这些过程并不是由一套始终光滑的动力学方程描述的，而是包含连续运动和离散物理模式切换。

今天学习的 **Hybrid Dynamics（混合动力学）** 就是研究这种系统的数学框架，而 **Saltation Matrix（跳跃灵敏度矩阵）** 则是分析接触事件如何改变预测误差、梯度和系统稳定性的核心工具。

本期精选两篇近期论文：

**[Lifted Multiple Shooting for Parallel-in-Time Contact-Rich Trajectory Optimization](<https://arxiv.org/abs/2611.28512>)**

2026-11-21 · Georgia Tech · Wei-Chen Li、Glen Chou

将接触冲量显式引入优化变量，结合 GPU 时间并行求解器，改善复杂接触任务中的轨迹优化成功率。

---

**[Contact-Rich Motion Planning via GPU-Parallel Mode Evaluation](<https://arxiv.org/abs/2609.21803>)**

2026-09-18 · TU Darmstadt · Jiayun Li、Georgia Chalvatzaki

CoMET：不再回避离散接触模式搜索，而是利用 GPU 同时评价大量接触序列，并在双臂翻转物体实验中验证可行性。

---

## 一、理论起源、学术派系与人物关系网

### 1.1 从非光滑动力学到现代机器人接触规划

| 时间 | 代表研究 | 理论贡献 |
|--------|--------|--------|
| 1958 | Aizerman、Gantmakher | 非光滑系统周期运动的稳定性分析，Saltation 理论的重要早期来源 |
| 1980 年代 | A. F. Filippov 等 | 不连续微分方程的系统化数学理论 |
| 2014 | Michael Posa、Cecilia Cantu、Russ Tedrake | 不预先指定接触顺序的刚体轨迹优化 |
| 2021 | Nathan Kong、Aaron Johnson 等 | Salted Kalman Filter、Hybrid iLQR |
| 2024 | Kong、Payne、Zhu、Johnson | 系统总结 Saltation Matrix 的机器人学应用 |
| 2026 | Lifted Multiple Shooting、CoMET | 接触冲量优化与 GPU 并行接触模式规划 |

这里需要区分两个理论起源：Saltation Matrix 源自非光滑动力系统的稳定性研究，而现代 Contact-Implicit Trajectory Optimization 则来自刚体接触力学与数值最优控制的发展。二者共同处理接触突变，但数学求解方式并不相同。

### 1.2 五位重点研究人物

![原讲义教学示意图 1](assets/047/diagram-1.svg)

根据 CMU、Georgia Tech、PEARL Lab 官方资料及论文作者记录整理。虚线不表示共同作者或直接师承关系。

**Aaron M. Johnson 与 Nathan Kong：** Johnson 的研究主要涉及接触动力学、足式机器人及混合系统控制。其公开履历确认 Kong 于 2018–2022 年接受他的博士指导，两人持续合作开展 Saltation Matrix、Hybrid iLQR 等研究。CMU 实验室资料还记录了 Kong 毕业后进入 Amazon Robotics、Meta 的经历。

**Georgia Chalvatzaki 与 Jiayun Li：** Chalvatzaki 于 2020 年获得博士学位，随后在德国发展结构化机器人学习研究，并建立 PEARL Lab。Jiayun Li 于 2023 年加入该实验室攻读博士，其官方主页确认博士导师为 Chalvatzaki，硕士期间由 Marc Toussaint 指导。这条学术路线连接了数值优化、概率推断与具身操作。

**Glen Chou：** 2022 年在 University of Michigan 获得博士学位，导师为 Dmitry Berenson 和 Necmiye Ozay，随后在 MIT CSAIL 接受 Russ Tedrake 的博士后指导，2024 年加入 Georgia Tech，建立 Trustworthy Robotics Lab。最新论文第一作者 Wei-Chen Li 也是 Georgia Tech 的机器人学博士生，两人具有明确的论文合作关系。

### 1.3 三种研究路线正在解决什么问题？

| 学术路线 | 主要思想 | 关键困难 |
|--------|--------|--------|
| Hybrid Systems | 显式建模模式切换与事件灵敏度 | 多重接触、切换顺序变化 |
| Contact-Implicit Optimization | 联合优化动作与接触力 | 非凸约束、局部最优 |
| Contact-Mode Search | 搜索接触序列，再优化连续运动 | 组合空间过大 |

对于 VLA 和 WAM，值得注意的是：传统机器人学并不缺乏物理接触知识，真正的研究难题是如何将这些知识转化为能够服务高维学习策略的表示、优化器或预测模型。

---

## 二、实际工程问题：为什么接触会让动力学突然改变？

假设机器人推动桌面上的一个方块。

教学自绘。自由运动、接触建立与持续推动具有不同的动力学结构。模式切换还可能伴随速度突变。

在自由运动阶段，机器人施加的控制输入主要影响自身。

一旦建立接触，机器人与方块之间形成机械耦合，控制输入开始影响物体。

如果世界模型只是学习：

$$
z_{t+1}=F_\theta(z_t,a_t)
$$

虽然理论上神经网络可以逼近复杂的状态转移，但如果训练数据无法充分覆盖接触边界，模型可能把接触前后的不同物理行为平均起来。

结果可能是：预测出的物体在尚未接触时就开始移动，或者机械臂已经接触物体，模型却仍预测自由运动。

这类问题需要从动力学结构上理解，而不只是增加网络参数量。

---

## 三、核心理论一：什么是 Hybrid Dynamical System？

定义机器人的连续状态：

$$
x=
\begin{bmatrix}
q\\
\dot q\\
p_o\\
v_o
\end{bmatrix}
$$

其中：

| 变量 | 工程含义 |
|--------|--------|
| $q$ | 机械臂关节角，rad |
| $\dot q$ | 关节角速度，rad/s |
| $p_o$ | 物体位置，m |
| $v_o$ | 物体线速度，m/s |

为简化符号，这里省略物体旋转状态。

再定义一个离散模式：

$$
m\in\mathcal M
$$

例如：

$$
\mathcal M=
\{\text{free},\text{stick},\text{slide}\}
$$

于是，连续动力学由当前模式决定：

$$
\boxed{
\dot x=f_m(x,u)
}
$$

这里 $u$ 表示控制输入，可以是关节力矩、速度参考或其他符合系统接口定义的动作。

**工程意义：** 同样的控制输入，在不同接触模式下可能产生完全不同的物体运动。

### 3.1 Guard：什么时候切换物理模式？

设机器人末端与物体表面之间的有符号距离为：

$$
d(x)
$$

当：

$$
d(x)>0
$$

机器人尚未接触物体。

接触事件的 Guard（切换条件）可以定义为：

$$
\boxed{
g(x)=d(x)=0,\qquad \dot d<0
}
$$

第二项表示机器人正在向物体表面接近。

Guard 在工程上可能来自碰撞几何计算、深度相机、FK、触觉或力传感器融合结果。

不能简单使用 RGB 图像中的两个物体边缘相接作为可靠的三维接触判据。

### 3.2 Reset Map：切换瞬间发生了什么？

在刚体碰撞近似下，系统位置通常保持连续，但速度可能瞬间变化：

$$
\boxed{
x^+=R(x^-)
}
$$

其中：

- $x^-$：事件发生前的状态。
- $x^+$：事件发生后的状态。
- $R$：Reset Map，即状态重置映射。

这里的“重置”不是清空机器人状态，而是根据碰撞、冲量和新约束计算事件后的速度等变量。

混合动力学的三个关键组成

![原讲义教学示意图 2](assets/047/diagram-2.svg)

连续动力学描述模式内部运动，Guard 描述切换条件，Reset Map 描述事件瞬间的状态变化。

---

## 四、核心理论二：接触冲量为什么会导致速度突变？

回顾机器人刚体动力学：

$$
M(q)\ddot q+b(q,\dot q)
=
Bu+J_c^\top f_c
$$

其中 $M$ 是质量矩阵，$J_c$ 是接触 Jacobian，$f_c$ 是接触力。

在非常短的理想碰撞时间内，对动力学方程进行积分。

如果假设质量矩阵近似不变，普通控制力和重力产生的冲量可以忽略，则得到：

$$
\boxed{
M(q)(\dot q^+-\dot q^-)
=
J_c^\top\Lambda
}
$$

其中：

$$
\Lambda=\int f_c(t)\,dt
$$

称为接触冲量（Contact Impulse）。

对于纯平移接触，冲量的单位为 N·s。

### 4.1 一个具体物理算例

假设一个质量为 0.5 kg 的运动物体以 0.2 m/s 的速度撞向固定表面。

如果碰撞后法向速度变为零，那么改变的动量大小为：

$$
|\Lambda|
=
m|v^+-v^-|
$$

$$
|\Lambda|
=
0.5\times0.2
=
0.1\ \mathrm{N\,s}
$$

若这部分冲量在 10 ms 内产生，则平均接触力大小约为：

$$
\bar F=\frac{0.1}{0.01}=10\ \mathrm N
$$

若碰撞持续时间只有 2 ms，平均力则约为 50 N。

### 交互实验：接触时间与碰撞力

有效碰撞质量 **kg**

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0.1 to 2
>
> **Step:** 0.1

碰撞前速度 **m/s**

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0.05 to 0.5
>
> **Step:** 0.05

假设碰撞持续时间 **ms**

> **Slider**
>
> Current value unavailable.
>
> **Range:** 1 to 50
>
> **Step:** 1

恢复系数（反弹程度）

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0 to 1
>
> **Step:** 0.1

---

接触冲量

N·s

平均接触力

N

一维刚体碰撞教学模型，假设固定碰撞表面，忽略其他外力。平均接触力不等于峰值接触力，不能直接用作真实机械臂的安全参数。

这解释了一个重要现象：即使两个动作的最终位置相同，接触前的速度以及机械结构柔顺性不同，也可能产生完全不同的冲击。

### 4.2 如何计算碰撞后的关节速度？

对于单个无摩擦、完全非弹性的接触约束：

$$
J_c\dot q^+=0
$$

由冲量方程：

$$
\dot q^+
=
\dot q^-+M^{-1}J_c^\top\Lambda
$$

代入接触约束：

$$
0=
J_c\dot q^-+
J_cM^{-1}J_c^\top\Lambda
$$

得到：

$$
\boxed{
\Lambda=
-(J_cM^{-1}J_c^\top)^{-1}
J_c\dot q^-
}
$$

进而：

$$
\boxed{
\dot q^+
=
\left[
I-M^{-1}J_c^\top
(J_cM^{-1}J_c^\top)^{-1}J_c
\right]\dot q^-
}
$$

这里要求相应矩阵可逆，并且假定当前接触是物理有效的压缩接触。多接触与摩擦需要进一步处理。

这个公式与第 043 讲的约束投影形式很相似，但本次采用质量矩阵定义的动力学度量，而不是普通的欧氏距离投影。

**工程区别：** 前者修正运动参考，后者计算碰撞导致的真实速度变化。

---

## 五、核心理论三：什么是 Saltation Matrix？

这是今天最重要的数学内容。

假设有两条几乎相同的机器人轨迹。

它们的初始位置仅相差 1 mm，但其中一条轨迹会比另一条更早接触物体。

因此，即使初始误差非常小，碰撞后的状态误差也可能发生明显变化。

微小状态误差如何导致不同的接触时刻？

![原讲义教学示意图 3](assets/047/diagram-3.svg)

教学示意。两条轨迹不仅碰撞前状态不同，碰撞时间也不同。因此只计算碰撞映射的 Jacobian 会遗漏事件时间变化带来的误差。

普通光滑系统可以使用：

$$
\delta\dot x=A\delta x
$$

其中：

$$
A=\frac{\partial f}{\partial x}
$$

描述误差如何随连续动力学演化。

但跨越接触事件时，我们还需要一个特殊的误差传播矩阵：

$$
\boxed{
\delta x^+=\Xi\delta x^-
}
$$

这里 $\Xi$ 就是 Saltation Matrix。

它不仅考虑 Reset Map 对状态的影响，还考虑**扰动改变事件发生时间**所产生的额外影响。

---

## 六、Saltation Matrix 的逐步推导

考虑一个不显式依赖时间的 Guard：

$$
g(x)=0
$$

假设事件前的动力学为：

$$
\dot x=f^-(x)
$$

事件后：

$$
\dot x=f^+(x)
$$

状态重置为：

$$
x^+=R(x^-)
$$

### 6.1 第一步：求接触时刻的变化

设名义轨迹在时间 $t_e$ 发生接触，而存在小扰动的轨迹在 $t_e+\delta t$ 发生接触。

在名义事件附近做一阶展开：

$$
g(x^-+\delta x^-+f^-\delta t)
\approx0
$$

由于名义状态满足：

$$
g(x^-)=0
$$

因此：

$$
\nabla g^\top\delta x^-
+
\nabla g^\top f^-\delta t=0
$$

得到：

$$
\boxed{
\delta t
=
-\frac{\nabla g^\top\delta x^-}
{\nabla g^\top f^-}
}
$$

**物理意义：** 当前状态误差会改变碰撞时间，而改变程度取决于机器人接近接触表面的速度。

例如机械臂距离表面存在 1 mm 的位置误差，法向接近速度为 0.1 m/s，那么事件时间误差约为：

$$
|\delta t|
=
\frac{0.001}{0.1}
=
0.01\ \mathrm s
$$

即 10 ms。

如果法向速度降低到 0.01 m/s，使用相同的一阶近似，时间误差会变成 100 ms。

当机器人几乎平行于表面运动时，分母可能非常小，事件时间对微小误差就会十分敏感。

### 6.2 第二步：考虑 Reset Map

定义：

$$
D R=\frac{\partial R}{\partial x}
$$

如果只考虑碰撞前状态的变化，事件后的状态误差可近似为：

$$
D R\,\delta x^-
$$

然而，这没有考虑两条轨迹事件时间不同的问题。

将两个轨迹比较到同一个物理时间，需要再加入：

$$
(DR\,f^- - f^+)\delta t
$$

所以：

$$
\delta x^+
=
DR\,\delta x^-
+
(DR\,f^- - f^+)\delta t
$$

### 6.3 第三步：代入事件时间误差

最终得到：

$$
\boxed{
\Xi
=
DR+
\frac{
(f^+-DR\,f^-)\nabla g^\top
}{
\nabla g^\top f^-
}
}
$$

这就是自主混合系统在单个规则事件附近的 Saltation Matrix。

| 公式部分 | 工程含义 |
|--------|--------|
| $DR$ | 碰撞映射本身对状态的敏感性 |
| $f^-$ | 事件前机器人运动规律 |
| $f^+$ | 事件后机器人运动规律 |
| $\nabla g$ | 接触边界在状态空间中的方向 |
| 第二项 | 因接触发生时间变化产生的额外误差 |

这正是 Kong 等人 2024 年综述重点讲解的理论工具。

该公式依赖局部可微性、横截切换条件以及一致的事件顺序，并不适用于任意同时发生的复杂碰撞。

---

## 七、完整数值算例：一个弹跳物体的 Saltation Matrix

为了真正理解公式，我们使用经典的一维弹跳球模型。

定义状态：

$$
x=
\begin{bmatrix}
h\\v
\end{bmatrix}
$$

其中 $h$ 是距离地面的高度，单位 m；$v$ 是竖直速度，单位 m/s。

自由运动动力学为：

$$
f(x)=
\begin{bmatrix}
v\\-g_0
\end{bmatrix}
$$

其中 $g_0=9.81\ \mathrm{m/s^2}$。

接触条件：

$$
g(x)=h=0
$$

因此：

$$
\nabla g=
\begin{bmatrix}
1\\0
\end{bmatrix}
$$

设恢复系数为 $e$，碰撞后的速度满足：

$$
v^+=-ev^-
$$

那么：

$$
R(h,v)=
\begin{bmatrix}
h\\-ev
\end{bmatrix}
$$

其 Jacobian：

$$
DR=
\begin{bmatrix}
1&0\\
0&-e
\end{bmatrix}
$$

### 7.1 代入事件前后动力学

$$
f^-=
\begin{bmatrix}
v^-\\-g_0
\end{bmatrix}
$$

$$
f^+=
\begin{bmatrix}
-ev^-\\-g_0
\end{bmatrix}
$$

将它们代入 Saltation 公式：

$$
\boxed{
\Xi=
\begin{bmatrix}
-e&0\\
-\dfrac{(1+e)g_0}{v^-}&-e
\end{bmatrix}
}
$$

假设：

$$
e=0.5,\qquad v^-=-1.0\ \mathrm{m/s}
$$

则：

$$
\boxed{
\Xi=
\begin{bmatrix}
-0.5&0\\
14.715&-0.5
\end{bmatrix}
}
$$

现在假设碰撞前存在 1 mm 高度误差，而速度没有误差：

$$
\delta x^-=
\begin{bmatrix}
0.001\\0
\end{bmatrix}
$$

那么：

$$
\delta x^+
=
\Xi\delta x^-
=
\begin{bmatrix}
-0.0005\\
0.014715
\end{bmatrix}
$$

结果是：虽然碰撞前只有高度误差，没有速度误差，但碰撞后，在同步时间比较意义下产生了约 0.0147 m/s 的速度误差。

如果只使用 Reset Map 的 Jacobian：

$$
DR\,\delta x^-=
\begin{bmatrix}
0.001\\0
\end{bmatrix}
$$

就完全遗漏了这一速度误差。

### 交互实验：为什么慢速接触附近的事件灵敏度可能很高？

碰撞前向下速度大小 **m/s**

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0.1 to 2
>
> **Step:** 0.1

恢复系数

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0.1 to 1
>
> **Step:** 0.1

碰撞前高度误差 **mm**

> **Slider**
>
> Current value unavailable.
>
> **Range:** 0.5 to 5
>
> **Step:** 0.5

一阶事件时间偏移大小

# ms

诱导速度误差大小

# m/s

这是局部一阶灵敏度计算。接近零碰撞速度时，横截条件可能失效，不能将公式无限外推。

注意：这并不意味着机器人接触时应该加速。

降低接触速度往往有助于减少碰撞冲击，但慢速或近切向接触也可能使接触时间、模式判断及其数学灵敏度变得更加复杂。两者讨论的是不同物理量。

---

## 八、Saltation Matrix 如何用于世界模型的误差传播？

假设世界模型对未来状态具有协方差：

$$
P^-=
\mathbb E[\delta x^-(\delta x^-)^\top]
$$

根据：

$$
\delta x^+=\Xi\delta x^-
$$

可以推导：

$$
\begin{aligned}
P^+
&=
\mathbb E[
\Xi\delta x^-(\delta x^-)^\top\Xi^\top
]\\
&=\Xi P^-\Xi^\top
\end{aligned}
$$

若额外考虑独立的事件重置噪声，可以写为：

$$
\boxed{
P^+=\Xi P^-\Xi^\top+Q_{\mathrm{event}}
}
$$

这正是混合系统 Kalman Filtering 与不确定性传播的重要基础。

### 8.1 工程数值例子

沿用上一节的弹跳球：

假设碰撞前高度标准差为：

$$
\sigma_h=1\ \mathrm{mm}
$$

速度标准差为：

$$
\sigma_v=0.01\ \mathrm{m/s}
$$

并假定二者独立，暂时忽略额外事件噪声。

则：

$$
P^-=
\begin{bmatrix}
10^{-6}&0\\
0&10^{-4}
\end{bmatrix}
$$

应用 Saltation Matrix 后，碰撞后速度方差为：

$$
P^+_{vv}
=
14.715^2\times10^{-6}
+
0.5^2\times10^{-4}
$$

所以速度标准差约为：

$$
\boxed{
\sigma_v^+\approx0.01554\ \mathrm{m/s}
}
$$

但如果只使用 Reset Map Jacobian，则得到：

$$
\sigma_v^+=0.005\ \mathrm{m/s}
$$

两种事件误差传播方式的区别



| method | 速度标准差 |
| --- | --- |
| 碰撞前 | 0.01 m/s |
| 仅 Reset Jacobian | 0.005 m/s |
| Saltation 更新 | 0.01554 m/s |



依据本讲弹跳球算例计算。忽略事件噪声，在局部线性近似下得到的预测标准差，并非论文实测数据。

这说明，忽略事件时间误差不仅可能产生错误梯度，还可能严重低估接触后的预测不确定性。

这与第 044 讲的共形预测形成互补：Saltation 分析解释不确定性为什么变化；Conformal Prediction 可以在适当统计条件下检验最终误差区间是否可靠。

---

## 九、关键算法：Hybrid iLQR 怎样利用 Saltation Matrix？

普通 iLQR 通常包含两个过程：

Forward Pass：通过动力学模型预测未来轨迹。

Backward Pass：利用动力学导数、任务代价和价值函数，优化控制序列。

对于混合系统，如果一个动作跨越接触事件，就不能始终使用普通连续 Jacobian。

设事件前的局部状态转移矩阵为：

$$
\Phi_-
$$

事件后的局部状态转移矩阵为：

$$
\Phi_+
$$

则跨越一次事件的局部状态灵敏度为：

$$
\boxed{
A_{\mathrm{hybrid}}
=
\Phi_+\Xi\Phi_-
}
$$

混合动力学的梯度传播路径

![原讲义教学示意图 4](assets/047/diagram-4.svg)

当一次控制周期内发生单个接触事件时，应将事件前后动力学与事件灵敏度组合，而不是简单忽略中间碰撞。

随后，这个 $A_{\mathrm{hybrid}}$ 可以进入 iLQR 的反向递推，帮助优化器计算动作变化如何影响未来任务状态。

但是，如果更新动作后产生了全新的接触事件顺序，原来的局部线性化可能不再有效。这时仍需要重新 Rollout、更新事件结构并进行线搜索或其他求解控制。

---

## 十、最新论文案例一：Lifted Multiple Shooting

2026 年 11 月 21 日 · Wei-Chen Li、Glen Chou · Georgia Tech

**[原论文](<https://arxiv.org/abs/2611.28512>) · [完整 HTML](<https://arxiv.org/html/2611.28512v1>)**

这篇论文距今天仅八天，其研究重点是：如何让数值优化器可靠地找到涉及复杂接触的机器人运动轨迹。

### 10.1 原始论文 Figure 1

## Lifted Multiple Shooting · 作者原始 Figure 1

App source (HTML and JavaScript)

![Original Figure 1 showing an Allegro hand rotating a sphere and manipulating a pen, with position and orientation errors over time](<https://arxiv.org/html/2611.28512v1/fig1.png>)

来源：Li &amp; Chou，arXiv:2611.28512v1，Figure 1。本次已核验作者原图。上方为灵巧手旋转球体，下方为手内调整笔的姿态，右侧为位置与四元数误差变化。图中属于规划仿真，不是真机实验成功率。[查看原始高清图](<https://arxiv.org/html/2611.28512v1/fig1.png>)。

### 10.2 普通 Multiple Shooting 有什么问题？

假设一个机器人轨迹优化问题为：

$$
\min_{x_{0:T},u_{0:T-1}}
\sum_{t=0}^{T-1}\ell(x_t,u_t)+\ell_T(x_T)
$$

需要满足：

$$
x_{t+1}=F(x_t,u_t)
$$

普通 Multiple Shooting 会把不同时间节点的机器人状态作为优化变量，通过约束保证相邻节点的运动相容。

但是，在发生接触时：

$$
F(x_t,u_t)
$$

内部还包含复杂的接触动力学求解。

如果当前机器人运动与物体完全没有接触，优化器可能很难获得有关“改变动作可以建立接触并推动物体”的有效局部梯度。

于是优化容易陷入不产生有效接触的局部解。

### 10.3 作者真正的改进是什么？

论文将接触冲量 $\Lambda_t$ 提升为独立的优化变量。

其核心优化结构可以整理为：

$$
\boxed{
\begin{aligned}
\min_{x,u,\Lambda}\quad&
\sum_t\ell(x_t,u_t)+\ell_T(x_T)\\
\mathrm{s.t.}\quad&
x_{t+1}=F_{\mathrm{int}}(x_t,u_t,\Lambda_t)\\
&\Lambda_t=F_{\mathrm{contact}}(x_t,u_t)\\
&\Lambda_t\in\mathcal F_\mu
\end{aligned}
}
$$

其中：

- $F_{\mathrm{int}}$：给定冲量后的状态积分。
- $F_{\mathrm{contact}}$：接触模型计算的物理冲量。
- $\mathcal F_\mu$：满足摩擦约束的冲量集合。

这里的关键不是允许机器人产生任意虚构接触力，而是让优化器可以直接调整冲量变量，同时逐渐满足冲量与物理模型的一致性约束。

### 10.4 实验：相同求解器下，改进到底有多大？

接触丰富任务的轨迹优化成功率



| task | Multiple Shooting | Lifted Multiple Shooting |
| --- | --- | --- |
| 推方块 | 40% | 98.5% |
| 推圆形物体 | 33.5% | 95.5% |
| 旋转方形旋钮 | 61.5% | 100% |
| 平面手指操作 | 89.5% | 99.5% |
| 手内旋转球体 | 13% | 94.5% |
| 手内调整笔 | 20% | 95.5% |



来源：原论文 Table II，均使用 IPOPT 求解器，比较不同轨迹优化问题表达方式。指标为仿真规划成功率，并非真实机器人 Episode 成功率。

手内旋转球体 Baseline

# 13.0%

Lifted Multiple Shooting

# 94.5%

在这项任务中，成功率提高 81.5 个百分点。

不过，不能因此认为 Lifted Multiple Shooting 比所有 Contact-Implicit 方法都更强。作者也报告了 IMPACT 在部分平面任务中能够达到相近甚至更高的成功率。

### 10.5 GPU 并行求解到底加速了什么？

作者还提出 IP-PAS 求解器，利用时间结构进行并行关联扫描。

传统轨迹优化中的前向或反向递推通常具有线性时间依赖。

而并行扫描有机会把相应运算的并行深度降低至：

$$
O(\log T)
$$

但这里的 $O(\log T)$ 指相关并行计算结构的深度，并不意味着完整的非线性优化总耗时为对数复杂度。

例如在手内调整笔任务上：

| 求解器 | 规划成功率 | 平均求解时间 |
|--------|--------|--------|
| IPOPT + Lifted | 95.5% | 21.6 s |
| FATROP + Lifted | 91.0% | 17.6 s |
| IP-PAS + Lifted | 92.5% | 5.66 s |

来源：Table II。三者均使用 Lifted 表达，但求解器不同。

这项结果特别值得 WAM 和 VLA 推理时优化研究关注：**算法表达方式与 GPU 并行求解方式是两个独立的科研增量。**

作者还进行了真实方块推动实验，证明规划轨迹能够迁移到物理系统，但未提供与所有 Baseline 对应的大规模真机成功率表。

---

## 十一、最新论文案例二：CoMET——为什么显式搜索接触模式仍然有价值？

2026 年 9 月 18 日 · Jiayun Li、Georgia Chalvatzaki · TU Darmstadt

**[Contact-Rich Motion Planning via GPU-Parallel Mode Evaluation](<https://arxiv.org/abs/2609.21803>)**

与上一篇论文不同，CoMET 并不试图完全避免离散接触模式搜索。

它认为，现代 GPU 已经能够并行处理大量轨迹优化问题，因此显式搜索本身可能重新成为具有竞争力的方法。

### 11.1 为什么接触模式搜索很困难？

假设双臂机器人翻转一个 L 形物体。

每条机械臂可以自由运动，也可以接触物体的不同表面。

如果每个阶段有 $K$ 种可能的联合接触模式，整个任务包含 $H$ 个阶段，那么在不考虑额外限制的情况下，候选模式序列数量可以达到：

$$
\boxed{
N_{\mathrm{sequence}}=K^H
}
$$

即使：

$$
K=5,\qquad H=8
$$

也会产生：

$$
5^8=390625
$$

种可能序列。

因此不能对所有候选序列进行昂贵的串行优化。

### 11.2 CoMET 的方法结构

接触模式扩展与并行轨迹优化

根据 CoMET 的 GPU 批量评价与接触序列邻域扩展机制绘制的教学流程图。不是作者原始架构图。

CoMET 为不同接触模式构造具有共享固定结构的约束优化问题，使 GPU 可以批量运行这些候选，而不要求所有候选具有完全相同的有效接触约束。

然后，根据当前较好的模式序列继续扩展附近的候选。

### 11.3 双臂翻转任务的实验结果

当允许的接触序列空间扩大至约 60 万个候选时，作者比较了三种搜索方式。

双臂 L 形物体翻转 · 规划成功次数



| method | 成功规划数 |
| --- | --- |
| 均匀随机采样 | 7 |
| MCTS | 26 |
| CoMET | 30 |



| 方法 | 成功率 | 中位规划时间 |
|--------|--------|--------|
| 随机采样 | 23.3% | 91.1 s |
| MCTS | 86.7% | 91.8 s |
| CoMET | **100%** | 95.4 s |

来源：CoMET Section IV-B，最大阶段数为 8 时的对照结果。各方法使用相同类型的轨迹评价器及预算，主要比较模式搜索方式。

这组实验很有启发性：CoMET 并不是简单使用更多计算时间获得更好的结果，而是在相近的规划成本下，更有效地分配候选评价预算。

### 11.4 真实双臂实验

真实机器人成功率

# 80%

12 / 15 次

末端跟踪频率

# 10 Hz

三相机 AprilTag 跟踪

作者使用两台 Franka Emika Panda 机械臂执行已规划好的多次支撑翻转动作。

[查看作者原始 Figure 1 双臂翻转实验图](<https://arxiv.org/html/2609.21803v1>)

但是真实实验失败的原因非常值得注意：由于实际接触动力学与规划模型存在差异，物体偏离了规划轨迹，而单纯的末端轨迹跟踪无法恢复。

作者因此指出力反馈和局部重规划是进一步改善系统的重要方向。

这说明：即使全局接触模式规划完全正确，仍然需要真实接触状态反馈来保证执行质量。

---

## 十二、两篇论文与经典 Saltation 方法有什么区别？

| 方法 | 如何处理接触 | 核心优势 |
|--------|--------|--------|
| Saltation / Hybrid iLQR | 显式分析事件前后状态与梯度 | 处理局部事件灵敏度 |
| Lifted Multiple Shooting | 直接优化接触冲量并约束其物理一致性 | 改善接触轨迹优化 |
| CoMET | 显式搜索模式序列并批量优化 | 利用不同接触策略 |
| 普通神经世界模型 | 从数据学习状态转移 | 表示复杂观测与未知环境 |

需要明确，两篇近期论文并非直接采用本讲推导的 Saltation Matrix 算法，而是代表解决同一类非光滑接触问题的其他技术路线。

这种区别对于论文阅读很重要：不能因为论文都研究 Contact-Rich Manipulation，就认为它们使用的是同一种数学机制。

---

## 十三、工程实践：如何实现一个最小 Saltation Matrix 模块？

下面给出自主系统、单个规则事件条件下的 NumPy 教学实现。

```python
import numpy as np

def saltation_matrix(
    reset_jacobian,
    f_before,
    f_after,
    guard_gradient,
    eps=1e-8,
):
    DR = np.asarray(reset_jacobian)
    fm = np.asarray(f_before)
    fp = np.asarray(f_after)
    n = np.asarray(guard_gradient)

    denominator = n @ fm

    if abs(denominator) < eps:
        raise ValueError(
            "Near-grazing event: "
            "saltation linearization unreliable"
        )

    correction = np.outer(
        fp - DR @ fm,
        n,
    ) / denominator

    return DR + correction
```

例如弹跳球：

```python
g = 9.81
e = 0.5
v = -1.0

DR = np.array([
    [1.0, 0.0],
    [0.0, -e]
])

f_before = np.array([v, -g])
f_after = np.array([-e * v, -g])

guard_gradient = np.array([1.0, 0.0])

Xi = saltation_matrix(
    DR,
    f_before,
    f_after,
    guard_gradient,
)

print(Xi)
```

理论输出：

```text
[[-0.5     0.   ]
 [14.715  -0.5  ]]
```

随后可以用于协方差传播：

```python
P_before = np.diag([
    0.001 ** 2,
    0.01 ** 2,
])

P_after = Xi @ P_before @ Xi.T

std_after = np.sqrt(np.diag(P_after))
```

实际高维机器人系统需要额外处理接触事件定位、时变 Guard、不同接触模式的状态空间、接触切换顺序及相应噪声模型。

代码中的 `eps` 只是数值检查，不能代替经过物理尺度归一化的奇异性判断。

---

## 十四、怎样把混合动力学引入 VLA 和 WAM？

这是本讲最值得进一步科研探索的部分。

### 14.1 普通世界模型的问题

普通 JEPA 世界模型可能采用：

$$
\hat z_{t+1}
=
F_\theta(z_t,a_t)
$$

在物理接触建立时，同一个 latent transition 网络需要同时描述自由运动、碰撞和持续接触。

一种可以研究的替代结构是显式引入接触模式：

$$
\boxed{
\hat z_{t+1}
=
F_{\theta,m_t}(z_t,a_t)
}
$$

同时预测下一步模式：

$$
\boxed{
p(m_{t+1}\mid z_t,m_t,a_t)
}
$$

这里的 $m_t$ 不再只是人工任务阶段标签，而是能够反映真实物理接触状态的变量。

Contact-Mode-Aware World Model · 研究架构

**视觉 + 本体状态 + 触觉历史**

相机、关节编码器、可用力反馈

**Observation Encoder**

连续 latent 状态

$z_t$

**Contact Mode Estimator**

接触模式概率

$p(m_t|h_t)$

**模式条件动力学预测**

同时输入候选 VLA Action Chunk

**预测未来状态、接触事件与不确定性**

**候选动作评价与闭环重规划**

保留独立物理安全保护

本讲提出的研究性组合结构，尚未通过实际实验验证。不能仅凭架构设计断言能够改善成功率。

### 14.2 为什么不应该把不同接触模式直接取平均？

假设某个状态下，世界模型判断未来有两种可能：

- 60% 概率保持接触，物体向右移动 5 cm。
- 40% 概率失去接触，物体保持不动。

如果只输出均值：

$$
\hat d=0.6\times5+0.4\times0=3\ \mathrm{cm}
$$

那么预测结果是移动 3 cm。

但在这个简化的双模式例子中，实际结果可能根本不是移动 3 cm，而是 0 cm 或 5 cm。

多模态物理预测与平均预测

![原讲义教学示意图 5](assets/047/diagram-5.svg)

教学示意。平均预测未必代表一种实际可能出现的物理状态；接触模式不确定性可能使未来分布呈现多峰结构。

一种更合理的模型可以保持模式条件预测：

$$
\boxed{
p(z_{t+1}|z_t,a_t)
=
\sum_m
p(m|h_t,a_t)
p(z_{t+1}|z_t,a_t,m)
}
$$

这允许规划器分别评价不同接触结果，而不是仅使用单一预测均值。

不过，模式数量很多时，也会带来额外的组合复杂度与训练困难。

---

## 十五、与你已有动作块验证研究的联系

在 PGWM 一类世界模型验证器中，可以定义执行第 $k$ 步时的预测误差：

$$
e_{t,k}
=
\|\hat z_{t+k}-z_{t+k}\|
$$

当误差超过阈值时触发重新规划。

今天的理论提供了一个新的研究视角：

**预测误差突增，究竟是机器人操作失败，还是正常的接触模式切换？**

例如：

| 事件 | 预测残差可能变化 | 是否应该立即截断 |
|--------|--------|--------|
| 正常建立抓取接触 | 增大 | 不一定 |
| 正常释放物体 | 增大 | 不一定 |
| 非预期滑移 | 增大或不变 | 需独立判断 |
| 接触后物体卡住 | 增大或不变 | 可能需要 |
| 光照突然变化 | 增大 | 未必需要 |

一种研究思路是让验证器同时预测模式一致性：

$$
p_\theta(m_{t+k}|h_t,A_t)
$$

并分别构建：

$$
e_{\mathrm{state}}
=
\|\hat z-z\|
$$

$$
e_{\mathrm{mode}}
=
-\log p_\theta(m_{\mathrm{actual}}|h_t,A_t)
$$

其中 $e_{\mathrm{mode}}$ 衡量实际接触模式在预测模型下的意外程度。

然后研究模式条件化的异常检测，而不是直接采用一个全局预测残差阈值。

但这种方法需要可靠的实际模式标签或模式估计器。若标签来自不准确的视觉分类器，可能只是将误差从世界模型转移到了接触识别模块。

另外，直接在 JEPA 潜空间使用 Saltation Matrix 也并不简单，因为潜变量未必具有明确的接触 Guard、物理坐标和 Reset Map。更稳妥的研究起点是显式物理状态、仿真接触数据或具有物理语义的辅助预测 Head。

---

## 十六、科研实验设计：怎样证明模型真正学会了接触物理？

建议使用同一个基础 VLA 和相同训练数据预算，在推物体、插接及双臂搬运任务中比较以下方法。

| 实验组 | 方法 | 研究目的 |
|--------|--------|--------|
| A | 普通 latent 世界模型 | 基线 |
| B | A + 更大网络容量 | 排除参数量增加的收益 |
| C | A + 接触模式辅助监督 | 验证模式信息 |
| D | Mode-Conditioned Dynamics | 验证动力学结构分解 |
| E | D + 事件感知误差传播 | 验证接触不确定性建模 |
| F | E + 闭环动作验证 | 验证实际控制收益 |

### 16.1 重点实验一：接触时间预测

不要只报告整体 latent MSE，还应记录模型预测的接触时间：

$$
\hat t_{\mathrm{contact}}
$$

与真实或仿真标注的接触时间：

$$
t_{\mathrm{contact}}
$$

之间的误差：

$$
\boxed{
E_{\mathrm{time}}
=
|\hat t_{\mathrm{contact}}
-t_{\mathrm{contact}}|
}
$$

单位可以使用 ms。

它能够直接检验模型是否学会了物理事件发生的时机，而不只是大致预测未来图像。

### 16.2 重点实验二：不同操作阶段的预测误差


| time | 普通世界模型 | 模式条件世界模型 |
| --- | --- | --- |
| −100 ms | 2 mm | 2.2 mm |
| −50 ms | 2.5 mm | 2.4 mm |
| 接触 | 12 mm | 5 mm |
| +50 ms | 16 mm | 7 mm |
| +100 ms | 11 mm | 6 mm |
| +150 ms | 7 mm | 5 mm |



建议的实验结果呈现形式，数据为教学假设，不代表真实方法已取得相应提升。横轴应对齐实际接触事件时间。

这种事件对齐分析比简单报告整条轨迹的平均预测误差更具有研究价值。

如果模型的改善主要发生在接触前后几十毫秒，就可以进一步研究它是否确实学会了接触模式切换，而不是一般性的预测能力提升。

### 16.3 重点实验三：Sim-to-Real 动力学扰动

分别改变：

| 扰动变量 | 重点观察 |
|--------|--------|
| 物体质量 | 接触后的速度与位移 |
| 摩擦系数 | Stick–Slip 切换 |
| 恢复系数 | 碰撞后速度变化 |
| 控制延迟 | 接触事件预测时间 |
| 表面位姿误差 | Guard 位置变化 |
| 传感器噪声 | 接触模式误判率 |

在 RM65-B 双臂平台上，如果暂时缺少可靠的接触力传感器，可以先在仿真中使用真实接触标签建立训练与评测协议，再研究真机视觉、本体和电流反馈能否提供足够的信息。不要直接把电机电流变化等同于精确接触冲量。

### 16.4 推荐评价指标

除了任务成功率，至少应关注接触模式 Macro F1、接触事件时间误差、接触前后预测残差、未来物体位姿误差、预测不确定性覆盖率、错误重规划率、真实恢复成功率以及端到端推理时间。

特别需要保持相同候选动作数量和基础策略，以避免把额外采样成本带来的收益误认为混合动力学建模的收益。

---

## 十七、常见误区与理论边界

| 常见误区 | 正确理解 |
|--------|--------|
| 混合动力学就是多个神经网络 | 还需要定义物理模式、切换条件及状态转移 |
| 接触一定产生速度突变 | 柔性接触可能在有限时间内连续变化 |
| Saltation Matrix 等于 Reset Jacobian | 前者还考虑事件时间变化 |
| 接触时误差增大就意味着操作失败 | 正常模式切换也可能造成误差变化 |
| 一个 Saltation Matrix 能处理全部接触 | 同时碰撞、事件顺序变化及近切向事件需要额外分析 |
| GPU 并行规划意味着实时控制 | 完整求解耗时仍取决于迭代、规模与硬件 |
| Contact-Implicit 一定优于模式搜索 | 两种方法具有不同的优化困难和计算优势 |
| 精确物理模型可以取代学习 | 未知材料、复杂视觉和动力学失配仍需要数据与反馈 |

尤其要注意 Grazing Event（近切向接触事件）：

$$
\nabla g^\top f^-\approx0
$$

此时 Saltation Matrix 可能变得病态，普通一阶灵敏度分析不再可靠。

工程中应检测这种情况，并考虑重新线性化、粒子预测、其他接触模型或更保守的控制策略，而不是直接使用数值极大的梯度更新机器人动作。

---

## 十八、课后思考题

**第 1 题：接触时间误差**

机械臂以 0.05 m/s 的法向速度接近固定表面，当前位置估计误差为 2 mm。假设局部速度恒定，接触时间误差的大小约为多少？

4 ms

10 ms

40 ms

100 ms

---

**第 2 题：Saltation Matrix**

某机器人接触物体前后的位置连续、速度发生突变。若两个相近轨迹具有不同的接触时间，是否只使用 Reset Map 的 Jacobian 就能完整描述一阶误差传播？

可以，因为 Reset Map 已经描述了速度变化

不可以，还需要考虑事件时间偏移

**第 3 题：科研开放题**

假设冻结的 $\pi_{0.5}$ 已经能够完成推物体任务，而 JEPA 世界模型在物体接触瞬间经常出现预测误差峰值。

请设计一种 Contact-Mode-Aware JEPA，并说明：

如何从仿真取得接触模式标签？如何预测下一步模式？怎样区分正常接触与非预期碰撞？如何通过相同参数量和训练预算下的对照实验证明模式分解有效？最后，怎样判断这种预测能力的改善是否真正提升了 VLA 的执行成功率？

---

## 十九、参考文献与建议阅读顺序

| 文献 | 阅读价值 |
|--------|--------|
| Aizerman &amp; Gantmakher, 1958. *On the Stability of Periodic Motions* | 非光滑系统稳定性理论起源 |
| Posa, Cantu &amp; Tedrake, IJRR 2014. [A Direct Method for Trajectory Optimization of Rigid Bodies Through Contact](<https://doi.org/10.1177/0278364913506757>) | Contact-Implicit 经典论文 |
| Kong et al., Automatica 2021. [The Salted Kalman Filter](<https://doi.org/10.1016/j.automatica.2021.109752>) | 混合系统状态估计 |
| Kong et al., 2024. [Saltation Matrices: The Essential Tool for Linearizing Hybrid Dynamical Systems](<https://arxiv.org/abs/2306.06862>) | 本讲最重要的数学参考 |
| Payne et al., 2024. [Hybrid Iterative Linear Quadratic Estimation](<https://arxiv.org/abs/2410.19958>) | 混合系统最优状态估计 |
| Li &amp; Chalvatzaki, 2026-09-18. [CoMET](<https://arxiv.org/abs/2609.21803>) | GPU 并行接触模式搜索 |
| Li &amp; Chou, 2026-11-21. [Lifted Multiple Shooting](<https://arxiv.org/abs/2611.28512>) | 接触冲量优化及并行求解 |

**开源学习资源：** CMU Robomechanics Lab 提供了 [Saltation-Tutorials](<https://github.com/robomechanics/Saltation-Tutorials>)，可以结合 2024 年综述中的碰撞、摩擦和协方差传播算例学习。

人物及实验室资料：[CMU Robomechanics Lab](<https://www.cmu.edu/me/robomechanicslab/people.html>)、[PEARL Lab](<https://pearl-lab.com/people/>)、[Georgia Tech Trustworthy Robotics Lab](<https://trustworthyrobotics.github.io/>)。

建议优先精读 Kong 等人的 2024 年综述 Section III–IV，掌握事件时间灵敏度的推导，再阅读两篇近期论文，理解传统混合动力学问题正在如何与 GPU 并行计算结合。

---

**一句话总结：** 混合动力学描述机器人如何在不同物理接触模式之间切换，Saltation Matrix 则揭示微小状态误差如何通过接触时间变化影响未来运动；对于现代 VLA 和 WAM，理解这些物理事件比单纯学习平均状态转移更有机会实现可靠的接触预测、动作优化与闭环控制。
