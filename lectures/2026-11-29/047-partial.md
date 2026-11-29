> **归档状态：原文片段，非完整讲义。**
>
> 讲义日期：2026-11-29（Asia/Shanghai）；第047讲。
> 来源对话：6aceb483-bf44-83ea-8e48-4b1b8d327b3d
> 来源消息：a019384c-d087-4306-8ab5-784537ee0adf
> 读取接口返回 truncated=true，仅取得前20,000字符；后续正文缺失，未补写。
> 下方保留接口返回的原文，包括公式、表格、图表源代码及链接。ChatGPT专用引用、图片组件和交互图表标记不保证在GitHub中渲染；未取得独立图片文件或原有PDF，不能视为已完整归档图表和附件。

---

具身智能理论学习 · 第 047 讲 · 2026 年 11 月 29 日

# 混合动力学（Hybrid Dynamics）与 Saltation Matrix：机器人如何跨越接触状态突变，实现可靠的物理预测与控制？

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

**urlLifted Multiple Shooting for Parallel-in-Time Contact-Rich Trajectory Optimizationhttps://arxiv.org/abs/2611.28512**

2026-11-21 · Georgia Tech · Wei-Chen Li、Glen Chou

将接触冲量显式引入优化变量，结合 GPU 时间并行求解器，改善复杂接触任务中的轨迹优化成功率。citeturn317319academia44

---

**urlContact-Rich Motion Planning via GPU-Parallel Mode Evaluationhttps://arxiv.org/abs/2609.21803**

2026-09-18 · TU Darmstadt · Jiayun Li、Georgia Chalvatzaki

CoMET：不再回避离散接触模式搜索，而是利用 GPU 同时评价大量接触序列，并在双臂翻转物体实验中验证可行性。citeturn995200view0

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

这里需要区分两个理论起源：Saltation Matrix 源自非光滑动力系统的稳定性研究，而现代 Contact-Implicit Trajectory Optimization 则来自刚体接触力学与数值最优控制的发展。二者共同处理接触突变，但数学求解方式并不相同。citeturn435743view1turn995200search2turn998897view0

### 1.2 五位重点研究人物

```svg
<svg viewBox="0 0 340 295" width="100%" xmlns="http://www.w3.org/2000/svg"><rect x="5" y="5" width="330" height="285" rx="10" fill="currentColor" fill-opacity=".025" stroke="currentColor" stroke-opacity=".12" /><rect x="12" y="17" width="151" height="48" rx="7" fill="#dceafa" stroke="#86acd0" /><text x="87" y="35" text-anchor="middle" font-size="11" font-weight="600" fill="#225a83">Aaron M. Johnson</text><text x="87" y="49" text-anchor="middle" font-size="9" fill="#225a83">CMU · Robomechanics Lab</text><rect x="177" y="17" width="151" height="48" rx="7" fill="#d9eee7" stroke="#84b8a6" /><text x="252" y="35" text-anchor="middle" font-size="10.5" font-weight="600" fill="#146c56">Georgia Chalvatzaki</text><text x="252" y="49" text-anchor="middle" font-size="9" fill="#146c56">TU Darmstadt · PEARL</text><path d="M87 65 V92 M252 65 V92" stroke="#558caf" stroke-width="2" /><text x="95" y="82" font-size="9" fill="currentColor">博士指导</text><text x="260" y="82" font-size="9" fill="currentColor">博士指导</text><rect x="12" y="93" width="151" height="45" rx="7" fill="#dceafa" stroke="#86acd0" /><text x="87" y="111" text-anchor="middle" font-size="11" font-weight="600" fill="#225a83">Nathan Kong</text><text x="87" y="125" text-anchor="middle" font-size="9" fill="#225a83">Saltation / Hybrid iLQR</text><rect x="177" y="93" width="151" height="45" rx="7" fill="#d9eee7" stroke="#84b8a6" /><text x="252" y="111" text-anchor="middle" font-size="11" font-weight="600" fill="#146c56">Jiayun Li</text><text x="252" y="125" text-anchor="middle" font-size="9" fill="#146c56">IMPACT / CoMET</text><path d="M87 138 V158 M252 138 V158" stroke="currentColor" stroke-opacity=".4" stroke-dasharray="4 3" /><rect x="12" y="159" width="151" height="27" rx="5" fill="#437eab" /><text x="87" y="176" text-anchor="middle" font-size="10" fill="white">事件灵敏度分析</text><rect x="177" y="159" width="151" height="27" rx="5" fill="#27866f" /><text x="252" y="176" text-anchor="middle" font-size="10" fill="white">接触模式搜索</text><path d="M87 186 V199 H252 V186 M170 199 V213" stroke="currentColor" stroke-opacity=".4" stroke-dasharray="4 3" fill="none" /><rect x="42" y="214" width="256" height="48" rx="7" fill="#f0e5ce" stroke="#c6ad80" /><text x="170" y="231" text-anchor="middle" font-size="12" font-weight="600" fill="#805c27">Glen Chou · Georgia Tech</text><text x="170" y="245" text-anchor="middle" font-size="9.5" fill="#805c27">接触约束优化 / Lifted Multiple Shooting</text><text x="170" y="279" text-anchor="middle" font-size="9" fill="currentColor">实线：确认的师承；虚线：技术问题关联</text></svg>
```

根据 CMU、Georgia Tech、PEARL Lab 官方资料及论文作者记录整理。虚线不表示共同作者或直接师承关系。

**entity["people","Aaron M. Johnson","CMU Robomechanics Lab robotics professor"] 与 Nathan Kong：** Johnson 的研究主要涉及接触动力学、足式机器人及混合系统控制。其公开履历确认 Kong 于 2018–2022 年接受他的博士指导，两人持续合作开展 Saltation Matrix、Hybrid iLQR 等研究。CMU 实验室资料还记录了 Kong 毕业后进入 Amazon Robotics、Meta 的经历。citeturn218598search14turn998897search2turn998897search6

**entity["people","Georgia Chalvatzaki","TU Darmstadt robotics professor"] 与 Jiayun Li：** Chalvatzaki 于 2020 年获得博士学位，随后在德国发展结构化机器人学习研究，并建立 PEARL Lab。Jiayun Li 于 2023 年加入该实验室攻读博士，其官方主页确认博士导师为 Chalvatzaki，硕士期间由 Marc Toussaint 指导。这条学术路线连接了数值优化、概率推断与具身操作。citeturn938115search1turn995200search0

**entity["people","Glen Chou","Georgia Tech Trustworthy Robotics Lab professor"]：** 2022 年在 University of Michigan 获得博士学位，导师为 Dmitry Berenson 和 Necmiye Ozay，随后在 MIT CSAIL 接受 Russ Tedrake 的博士后指导，2024 年加入 Georgia Tech，建立 Trustworthy Robotics Lab。最新论文第一作者 Wei-Chen Li 也是 Georgia Tech 的机器人学博士生，两人具有明确的论文合作关系。citeturn435743search4turn405869search1turn218598view0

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

\[
z_{t+1}=F_\theta(z_t,a_t)
\]

虽然理论上神经网络可以逼近复杂的状态转移，但如果训练数据无法充分覆盖接触边界，模型可能把接触前后的不同物理行为平均起来。

结果可能是：预测出的物体在尚未接触时就开始移动，或者机械臂已经接触物体，模型却仍预测自由运动。

这类问题需要从动力学结构上理解，而不只是增加网络参数量。

---

## 三、核心理论一：什么是 Hybrid Dynamical System？

定义机器人的连续状态：

\[
x=
\begin{bmatrix}
q\\
\dot q\\
p_o\\
v_o
\end{bmatrix}
\]

其中：

| 变量 | 工程含义 |
|--------|--------|
| \(q\) | 机械臂关节角，rad |
| \(\dot q\) | 关节角速度，rad/s |
| \(p_o\) | 物体位置，m |
| \(v_o\) | 物体线速度，m/s |

为简化符号，这里省略物体旋转状态。

再定义一个离散模式：

\[
m\in\mathcal M
\]

例如：

\[
\mathcal M=
\{\text{free},\text{stick},\text{slide}\}
\]

于是，连续动力学由当前模式决定：

\[
\boxed{
\dot x=f_m(x,u)
}
\]

这里 \(u\) 表示控制输入，可以是关节力矩、速度参考或其他符合系统接口定义的动作。

**工程意义：** 同样的控制输入，在不同接触模式下可能产生完全不同的物体运动。

### 3.1 Guard：什么时候切换物理模式？

设机器人末端与物体表面之间的有符号距离为：

\[
d(x)
\]

当：

\[
d(x)>0
\]

机器人尚未接触物体。

接触事件的 Guard（切换条件）可以定义为：

\[
\boxed{
g(x)=d(x)=0,\qquad \dot d<0
}
\]

第二项表示机器人正在向物体表面接近。

Guard 在工程上可能来自碰撞几何计算、深度相机、FK、触觉或力传感器融合结果。

不能简单使用 RGB 图像中的两个物体边缘相接作为可靠的三维接触判据。

### 3.2 Reset Map：切换瞬间发生了什么？

在刚体碰撞近似下，系统位置通常保持连续，但速度可能瞬间变化：

\[
\boxed{
x^+=R(x^-)
}
\]

其中：

- \(x^-\)：事件发生前的状态。
- \(x^+\)：事件发生后的状态。
- \(R\)：Reset Map，即状态重置映射。

这里的“重置”不是清空机器人状态，而是根据碰撞、冲量和新约束计算事件后的速度等变量。

混合动力学的三个关键组成

```svg
<svg viewBox="0 0 340 188" width="100%" xmlns="http://www.w3.org/2000/svg"><rect x="8" y="15" width="137" height="54" rx="8" fill="#dceafa" stroke="#86acd0" /><text x="76" y="34" text-anchor="middle" font-size="12" font-weight="600" fill="#225a83">模式 m₁</text><text x="76" y="51" text-anchor="middle" font-size="10" fill="#225a83">连续动力学 f₁</text><rect x="195" y="15" width="137" height="54" rx="8" fill="#d9eee7" stroke="#84b8a6" /><text x="263" y="34" text-anchor="middle" font-size="12" font-weight="600" fill="#146c56">模式 m₂</text><text x="263" y="51" text-anchor="middle" font-size="10" fill="#146c56">连续动力学 f₂</text><path d="M145 41 H195 l-7 -5 m7 5 l-7 5" stroke="#c48143" stroke-width="2.5" fill="none" /><rect x="94" y="89" width="152" height="34" rx="6" fill="#f0e5ce" stroke="#c4ac79" /><text x="170" y="103" text-anchor="middle" font-size="10" font-weight="600" fill="#805c27">Guard：g(x) = 0</text><text x="170" y="115" text-anchor="middle" font-size="9" fill="#805c27">判断何时发生切换</text><path d="M170 41 V89 M170 123 V140" stroke="#b18a57" stroke-width="1.5" stroke-dasharray="4 3" /><rect x="94" y="140" width="152" height="34" rx="6" fill="#f0e5ce" stroke="#c4ac79" /><text x="170" y="154" text-anchor="middle" font-size="10" font-weight="600" fill="#805c27">Reset：x⁺ = R(x⁻)</text><text x="170" y="166" text-anchor="middle" font-size="9" fill="#805c27">计算切换后的状态</text></svg>
```

连续动力学描述模式内部运动，Guard 描述切换条件，Reset Map 描述事件瞬间的状态变化。

---

## 四、核心理论二：接触冲量为什么会导致速度突变？

回顾机器人刚体动力学：

\[
M(q)\ddot q+b(q,\dot q)
=
Bu+J_c^\top f_c
\]

其中 \(M\) 是质量矩阵，\(J_c\) 是接触 Jacobian，\(f_c\) 是接触力。

在非常短的理想碰撞时间内，对动力学方程进行积分。

如果假设质量矩阵近似不变，普通控制力和重力产生的冲量可以忽略，则得到：

\[
\boxed{
M(q)(\dot q^+-\dot q^-)
=
J_c^\top\Lambda
}
\]

其中：

\[
\Lambda=\int f_c(t)\,dt
\]

称为接触冲量（Contact Impulse）。

对于纯平移接触，冲量的单位为 N·s。

### 4.1 一个具体物理算例

假设一个质量为 0.5 kg 的运动物体以 0.2 m/s 的速度撞向固定表面。

如果碰撞后法向速度变为零，那么改变的动量大小为：

\[
|\Lambda|
=
m|v^+-v^-|
\]

\[
|\Lambda|
=
0.5\times0.2
=
0.1\ \mathrm{N\,s}
\]

若这部分冲量在 10 ms 内产生，则平均接触力大小约为：

\[
\bar F=\frac{0.1}{0.01}=10\ \mathrm N
\]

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

\[
J_c\dot q^+=0
\]

由冲量方程：

\[
\dot q^+
=
\dot q^-+M^{-1}J_c^\top\Lambda
\]

代入接触约束：

\[
0=
J_c\dot q^-+
J_cM^{-1}J_c^\top\Lambda
\]

得到：

\[
\boxed{
\Lambda=
-(J_cM^{-1}J_c^\top)^{-1}
J_c\dot q^-
}
\]

进而：

\[
\boxed{
\dot q^+
=
\left[
I-M^{-1}J_c^\top
(J_cM^{-1}J_c^\top)^{-1}J_c
\right]\dot q^-
}
\]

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

```svg
<svg viewBox="0 0 340 245" width="100%" xmlns="http://www.w3.org/2000/svg"><path d="M37 208 H322 M37 208 V20" stroke="currentColor" stroke-opacity=".45" stroke-width="1.5" /><text x="178" y="238" text-anchor="middle" font-size="10" fill="currentColor">物理时间 t</text><text x="11" y="14" font-size="10" fill="currentColor">距表面高度 h</text><path d="M37 173 H322" stroke="#b07c48" stroke-width="2" /><text x="306" y="165" text-anchor="end" font-size="10" fill="#b07c48">接触表面 h = 0</text><path d="M48 37 Q100 40 138 105 Q155 137 173 173 Q198 113 228 120 Q259 133 277 173" stroke="#3985ba" stroke-width="2.7" fill="none" /><path d="M48 53 Q91 59 122 118 Q137 146 150 173 Q174 112 205 126 Q234 143 252 173" stroke="#29967b" stroke-width="2.7" fill="none" /><path d="M150 173 V210 M173 173 V210" stroke="currentColor" stroke-opacity=".5" stroke-dasharray="4 3" /><circle cx="150" cy="173" r="5" fill="#29967b" /><circle cx="173" cy="173" r="5" fill="#3985ba" /><path d="M150 192 H173" stroke="#d18446" stroke-width="2" /><text x="161" y="187" text-anchor="middle" font-size="10" fill="#d18446">δt</text><text x="95" y="27" text-anchor="middle" font-size="10" fill="#3985ba">名义轨迹</text><text x="104" y="72" text-anchor="middle" font-size="10" fill="#29967b">扰动轨迹</text></svg>
```

教学示意。两条轨迹不仅碰撞前状态不同，碰撞时间也不同。因此只计算碰撞映射的 Jacobian 会遗漏事件时间变化带来的误差。

普通光滑系统可以使用：

\[
\delta\dot x=A\delta x
\]

其中：

\[
A=\frac{\partial f}{\partial x}
\]

描述误差如何随连续动力学演化。

但跨越接触事件时，我们还需要一个特殊的误差传播矩阵：

\[
\boxed{
\delta x^+=\Xi\delta x^-
}
\]

这里 \(\Xi\) 就是 Saltation Matrix。

它不仅考虑 Reset Map 对状态的影响，还考虑**扰动改变事件发生时间**所产生的额外影响。

---

## 六、Saltation Matrix 的逐步推导

考虑一个不显式依赖时间的 Guard：

\[
g(x)=0
\]

假设事件前的动力学为：

\[
\dot x=f^-(x)
\]

事件后：

\[
\dot x=f^+(x)
\]

状态重置为：

\[
x^+=R(x^-)
\]

### 6.1 第一步：求接触时刻的变化

设名义轨迹在时间 \(t_e\) 发生接触，而存在小扰动的轨迹在 \(t_e+\delta t\) 发生接触。

在名义事件附近做一阶展开：

\[
g(x^-+\delta x^-+f^-\delta t)
\approx0
\]

由于名义状态满足：

\[
g(x^-)=0
\]

因此：

\[
\nabla g^\top\delta x^-
+
\nabla g^\top f^-\delta t=0
\]

得到：

\[
\boxed{
\delta t
=
-\frac{\nabla g^\top\delta x^-}
{\nabla g^\top f^-}
}
\]

**物理意义：** 当前状态误差会改变碰撞时间，而改变程度取决于机器人接近接触表面的速度。

例如机械臂距离表面存在 1 mm 的位置误差，法向接近速度为 0.1 m/s，那么事件时间误差约为：

\[
|\delta t|
=
\frac{0.001}{0.1}
=
0.01\ \mathrm s
\]

即 10 ms。

如果法向速度降低到 0.01 m/s，使用相同的一阶近似，时间误差会变成 100 ms。

当机器人几乎平行于表面运动时，分母可能非常小，事件时间对微小误差就会十分敏感。

### 6.2 第二步：考虑 Reset Map

定义：

\[
D R=\frac{\partial R}{\partial x}
\]

如果只考虑碰撞前状态的变化，事件后的状态误差可近似为：

\[
D R\,\delta x^-
\]

然而，这没有考虑两条轨迹事件时间不同的问题。

将两个轨迹比较到同一个物理时间，需要再加入：

\[
(DR\,f^- - f^+)\delta t
\]

所以：

\[
\delta x^+
=
DR\,\delta x^-
+
(DR\,f^- - f^+)\delta t
\]

### 6.3 第三步：代入事件时间误差

最终得到：

\[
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
\]

这就是自主混合系统在单个规则事件附近的 Saltation Matrix。

| 公式部分 | 工程含义 |
|--------|--------|
| \(DR\) | 碰撞映射本身对状态的敏感性 |
| \(f^-\) | 事件前机器人运动规律 |
| \(f^+\) | 事件后机器人运动规律 |
| \(\nabla g\) | 接触边界在状态空间中的方向 |
| 第二项 | 因接触发生时间变化产生的额外误差 |

这正是 Kong 等人 2024 年综述重点讲解的理论工具。citeturn998897view1

该公式依赖局部可微性、横截切换条件以及一致的事件顺序，并不适用于任意同时发生的复杂碰撞。

---

## 七、完整数值算例：一个弹跳物体的 Saltation Matrix

为了真正理解公式，我们使用经典的一维弹跳球模型。

定义状态：

\[
x=
\begin{bmatrix}
h\\v
\end{bmatrix}
\]

其中 \(h\) 是距离地面的高度，单位 m；\(v\) 是竖直速度，单位 m/s。

自由运动动力学为：

\[
f(x)=
\begin{bmatrix}
v\\-g_0
\end{bmatrix}
\]

其中 \(g_0=9.81\ \mathrm{m/s^2}\)。

接触条件：

\[
g(x)=h=0
\]

因此：

\[
\nabla g=
\begin{bmatrix}
1\\0
\end{bmatrix}
\]

设恢复系数为 \(e\)，碰撞后的速度满足：

\[
v^+=-ev^-
\]

那么：

\[
R(h,v)=
\begin{bmatrix}
h\\-ev
\end{bmatrix}
\]

其 Jacobian：

\[
DR=
\begin{bmatrix}
1&0\\
0&-e
\end{bmatrix}
\]

### 7.1 代入事件前后动力学

\[
f^-=
\begin{bmatrix}
v^-\\-g_0
\end{bmatrix}
\]

\[
f^+=
\begin{bmatrix}
-ev^-\\-g_0
\end{bmatrix}
\]

将它们代入 Saltation 公式：

\[
\boxed{
\Xi=
\begin{bmatrix}
-e&0\\
-\dfrac{(1+e)g_0}{v^-}&-e
\end{bmatrix}
}
\]

假设：

\[
e=0.5,\qquad v^-=-1.0\ \mathrm{m/s}
\]

则：

\[
\boxed{
\Xi=
\begin{bmatrix}
-0.5&0\\
14.715&-0.5
\end{bmatrix}
}
\]

现在假设碰撞前存在 1 mm 高度误差，而速度没有误差：

\[
\delta x^-=
\begin{bmatrix}
0.001\\0
\end{bmatrix}
\]

那么：

\[
\delta x^+
=
\Xi\delta x^-
=
\begin{bmatrix}
-0.0005\\
0.014715
\end{bmatrix}
\]

结果是：虽然碰撞前只有高度误差，没有速度误差，但碰撞后，在同步时间比较意义下产生了约 0.0147 m/s 的速度误差。

如果只使用 Reset Map 的 Jacobian：

\[
DR\,\delta x^-=
\begin{bmatrix}
0.001\\0
\end{bmatrix}
\]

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

\[
P^-=
\mathbb E[\delta x^-(\delta x^-)^\top]
\]

根据：

\[
\delta x^+=\Xi\delta x^-
\]

可以推导：

\[
\begin{aligned}
P^+
&=
\mathbb E[
\Xi\delta x^-(\delta x^-)^\top\Xi^\top
]\\
&=\Xi P^-\Xi^\top
\end{aligned}
\]

若额外考虑独立的事件重置噪声，可以写为：

\[
\boxed{
P^+=\Xi P^-\Xi^\top+Q_{\mathrm{event}}
}
\]

这正是混合系统 Kalman Filtering 与不确定性传播的重要基础。

### 8.1 工程数值例子

沿用上一节的弹跳球：

假设碰撞前高度标准差为：

\[
\sigma_h=1\ \mathrm{mm}
\]

速度标准差为：

\[
\sigma_v=0.01\ \mathrm{m/s}
\]

并假定二者独立，暂时忽略额外事件噪声。

则：

\[
P^-=
\begin{bmatrix}
10^{-6}&0\\
0&10^{-4}
\end{bmatrix}
\]

应用 Saltation Matrix 后，碰撞后速度方差为：

\[
P^+_{vv}
=
14.715^2\times10^{-6}
+
0.5^2\times10^{-4}
\]

所以速度标准差约为：

\[
\boxed{
\sigma_v^+\approx0.01554\ \mathrm{m/s}
}
\]

但如果只使用 Reset Map Jacobian，则得到：

\[
\sigma_v^+=0.005\ \mathrm{m/s}
\]

两种事件误差传播方式的区别

genui{"charts_widget_v2":{"content":{"chartType":"bar","xKey":"method","series":[{"dataKey":"std","label":"\u901f\u5ea6\u6807\u51c6\u5dee","valueSuffix":" m/s"}],"yAxisMin":0,"data":[{"method":"\u78b0\u649e\u524d","std":0.01},{"method":"\u4ec5 Reset Jacobian","std":0.005},{"method":"Saltation \u66f4\u65b0","std":0.01554}]}}}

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

\[
\Phi_-
\]

事件后的局部状态转移矩阵为：

\[
\Phi_+
\]

则跨越一次事件的局部状态灵敏度为：

\[
\boxed{
A_{\mathrm{hybrid}}
=
\Phi_+\Xi\Phi_-
}
\]

混合动力学的梯度传播路径

```svg
<svg viewBox="0 0 340 160" width="100%" xmlns="http://www.w3.org/2000/svg"><rect x="8" y="25" width="100" height="48" rx="7" fill="#dceafa" stroke="#85acd0" /><text x="58" y="43" text-anchor="middle" font-size="11" font-weight="600" fill="#225a83">自由运动</text><text x="58" y="58" text-anchor="middle" font-size="13" fill="#225a83">Φ₋</text><rect x="120" y="25" width="100" height="48" rx="7" fill="#f0e5ce" stroke="#c6ad80" /><text x="170" y="43" text-anchor="middle" font-size="11" font-weight="600" fill="#805c27">接触事件</text><text x="170" y="59" text-anchor="middle" font-size="16" fill="#805c27">Ξ</text><rect x="232" y="25" width="100" height="48" rx="7" fill="#d9eee7" stroke="#84b8a6" /><text x="282" y="43" text-anchor="middle" font-size="11" font-weight="600" fill="#146c56">接触后运动</text><text x="282" y="58" text-anchor="middle" font-size="13" fill="#146c56">Φ₊</text><path d="M108 49 H120 M220 49 H232" stroke="currentColor" stroke-opacity=".5" stroke-width="2" /><path d="M58 73 V92 H282 V73 M170 92 V107" stroke="currentColor" stroke-opacity=".4" fill="none" /><rect x="47" y="108" width="246" height="33" rx="6" fill="#437fae" /><text x="170" y="129" text-anchor="middle" font-size="12" fill="white">整体状态灵敏度 A = Φ₊ Ξ Φ₋</text></svg>
```

当一次控制周期内发生单个接触事件时，应将事件前后动力学与事件灵敏度组合，而不是简单忽略中间碰撞。

随后，这个 \(A_{\mathrm{hybrid}}\) 可以进入 iLQR 的反向递推，帮助优化器计算动作变化如何影响未来任务状态。

但是，如果更新动作后产生了全新的接触事件顺序，原来的局部线性化可能不再有效。这时仍需要重新 Rollout、更新事件结构并进行线搜索或其他求解控制。

---

## 十、最新论文案例一：Lifted Multiple Shooting

2026 年 11 月 21 日 · Wei-Chen Li、Glen Chou · Georgia Tech

**url原论文https://arxiv.org/abs/2611.28512 · url完整 HTMLhttps://arxiv.org/html/2611.28512v1**

这篇论文距今天仅八天，其研究重点是：如何让数值优化器可靠地找到涉及复杂接触的机器人运动轨迹。

### 10.1 原始论文 Figure 1

## Lifted Multiple Shooting · 作者原始 Figure 1

App source (HTML and JavaScript)

```html

  <div style="background:#fff;padding:5px;border-radius:8px">
    <img src="https://arxiv.org/html/2611.28512v1/fig1.png" alt="Original Figure 1 showing an Allegro hand rotating a sphere and manipulating a pen, with position and orientation errors over time" style="display:block;width:100%;height:auto"/>
  </div>

```

来源：Li &amp; Chou，arXiv:2611.28512v1，Figure 1。本次已核验作者原图。上方为灵巧手旋转球体，下方为手内调整笔的姿态，右侧为位置与四元数误差变化。图中属于规划仿真，不是真机实验成功率。url查看原始高清图https://arxiv.org/html/2611.28512v1/fig1.png。

### 10.2 普通 Multiple Shooting 有什么问题？

假设一个机器人轨迹优化问题为：

\[
\min_{x_{0:T},u_{0:T-1}}
\sum_{t=0}^{T-1}\ell(x_t,u_t)+\ell_T(x_T)
\]

需要满足：

\[
x_{t+1}=F(x_t,u_t)
\]

普通 Multiple Shooting 会把不同时间节点的机器人状态作为优化变量，通过约束保证相邻节点的运动相容。

但是，在发生接触时：

\[
F(x_t,u_t)
\]

内部还包含复杂的接触动力学求解。

如果当前机器人运动与物体完全没有接触，优化器可能很难获得有关“改变动作可以建立接触并推动物体”的有效局部梯度。

于是优化容易陷入不产生有效接触的局部解。

### 10.3 作者真正的改进是什么？

论文将接触冲量 \(\Lambda_t\) 提升为独立的优化变量。

其核心优化结构可以整理为：

\[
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
\]

其中：

- \(F_{\mathrm{int}}\)：给定冲量后的状态积分。
- \(F_{\mathrm{contact}}\)：接触模型计算的物理冲量。
- \(\mathcal F_\mu\)：满足摩擦约束的冲量集合。

这里的关键不是允许机器人产生任意虚构接触力，而是让优化器可以直接调整冲量变量，同时逐渐满足冲量与物理模型的一致性约束。citeturn218598view1

### 10.4 实验：相同求解器下，改进到底有多大？

接触丰富任务的轨迹优化成功率

