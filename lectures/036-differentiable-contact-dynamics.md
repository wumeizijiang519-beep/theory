# 第036讲｜接触动力学与可微物理：从 Signorini 互补约束到灵巧操作、梯度规划与 Sim-to-Real

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 18 日

难度 ★★★★★  建议学习 25–30 分钟  前置：刚体动力学、Jacobian、约束优化、MPC、反向传播

上一讲讨论了长时序动作块的信用分配：机器人如何知道哪一步真正帮助或损害了最终任务。今天研究一个更底层的难题：**机器人碰到物体的瞬间，物理状态为什么会不连续？为什么这种不连续会让世界模型和梯度优化器难以学习正确动作？**

例如灵巧手准备旋转一个杯子。在尚未碰到杯子时，指尖移动几毫米几乎不会改变杯子状态；一旦发生接触，同样的微小动作可能推动杯子、产生摩擦或改变抓取点。传统梯度优化器却可能因为当前没有接触，得出“移动指尖无法影响杯子”的错误优化方向。

今天从接触互补约束推导这一问题，并重点分析两篇近一个月的论文：


*原对话图组待补。*


**[CQDC-Warp: GPU-Accelerated Differentiable Quasi-Dynamic Simulation for Contact-Rich Manipulation](<https://arxiv.org/abs/2610.21349>)**

2026-10-15 · 北京大学 / Galbot / 清华大学团队

研究如何使用 GPU 可微准动态模型，高效生成灵巧手接触操作轨迹。

---


*原对话图组待补。*


**[DiffContact: Differentiable Contact Dynamics for Policy Learning and Contact-Implicit Trajectory Optimization](<https://arxiv.org/abs/2610.35852>)**

2026-10-26 首发 · 11-02 更新 · KAIST

研究如何在保持真实硬接触仿真的同时，为策略学习提供能够跨越接触模式的平滑梯度。

---

## 一、理论起源：谁建立了现代机器人接触动力学？

接触动力学的理论谱系，比现代强化学习和 VLA 早得多。它来自经典力学、非光滑数学、优化理论和机器人控制四条相互交汇的路线。

### 1.1 重要理论节点

1. **17–18 世纪：Amontons 与 Coulomb**
   
   建立干摩擦力与法向载荷之间的经验关系。Amontons 于 1699 年提出相关比例规律，Coulomb 后续通过摩擦实验完善静摩擦和滑动摩擦描述。
2. **20 世纪：Signorini、Moreau 等人的非光滑接触理论**
   
   以单侧不可穿透约束、互补条件、微分包含和冲量描述接触与碰撞，为现代刚体接触仿真奠定数学基础。
3. **1996：David E. Stewart 与 Jeffrey C. Trinkle**
   
   提出著名的刚体隐式时间步进方法，使用互补约束处理库仑摩擦和非弹性碰撞，而不必预先枚举所有碰撞事件。
4. **2013–2014：Michael Posa、Cecilia Cantu 与 Russ Tedrake**
   
   将 Contact-Implicit Trajectory Optimization 推进到机器人轨迹规划，使优化器能够在不事先指定完整接触模式序列的条件下规划运动。
5. **2026：可微接触与 GPU 并行规划**
   
   近期工作进一步解决两个瓶颈：如何得到有用的接触梯度，以及如何把大量接触计算高效部署到 GPU。

需要区分最早的物理规律与后续机器人算法：Coulomb 并没有提出现代 Contact-Implicit MPC；Stewart–Trinkle 也不是最早发现摩擦的人。他们的贡献是将既有接触物理与非光滑数学发展为适合数值仿真的计算框架。

### 1.2 人物关系网：哪些是真实师承，哪些只是方法继承？

现代接触规划的学术谱系

![原讲义教学示意图 1](assets/036/diagram-1.svg)

教学绘制的技术关系网。实线横向师承只在文字中确认；虚线与分支连线代表研究思想的继承，不表示组织或导师关系。

其中有几条值得核实的人物关系：

**Russ Tedrake → Michael Posa** 是确证的导师—学生关系。Posa 在 MIT 的博士研究由 Tedrake 指导，并在其 Robot Locomotion Group 从事摩擦接触规划研究。

**Leonidas J. Guibas → Li Yi、He Wang** 则是另一个值得注意的学术谱系。清华大学的 Li Yi 与北京大学的 He Wang 均在 Stanford 获得博士学位，公开履历均确认由 Guibas 指导。两人还合作发表过 GSPN、SAPIEN 等三维几何与机器人研究成果。

2026 年 CQDC-Warp 的作者名单再次包含 Li Yi 与 He Wang，体现了从三维几何感知到接触物理规划的研究交汇。但不能仅凭两人同属 Guibas 学术谱系，就认定论文所有学生作者之间存在师承关系。

**Hae-Won Park** 是 KAIST 机械工程系的足式机器人研究者，曾在 University of Illinois 任教，并有 MIT 研究经历。DiffContact 四位作者均署名 KAIST，属于可确认的团队合作；对具体博士导师关系，目前不作超出公开证据的推断。尤其要注意不要与 MIT Media Lab 从事社交机器人研究的同名研究者混淆。

这两条现代研究路线也有明显区别：北京大学—清华相关团队更强调几何、优化与高吞吐灵巧操作；KAIST 研究则更聚焦硬接触动力学、可微控制与真实足式运动。

---

## 二、核心理论一：接触到底有哪些不同模式？

考虑机械手指与桌面上的物体发生接触。

在最简单的单点刚体模型中，接触具有三个主要状态：

接触模式：分离、粘着与滑动

教学自绘。绿色表示法向作用，橙色表示运动方向，红色表示摩擦反向作用；示意图未按实际力和速度比例绘制。

### 2.1 分离（Separation）

接触间隙：

$$
g>0
$$

物体与手指没有直接接触，理想情况下法向接触力：

$$
f_n=0
$$

### 2.2 粘着（Sticking）

当接触间隙为零：

$$
g=0
$$

但沿接触面的相对速度为零：

$$
v_t=0
$$

摩擦力可以在摩擦锥内部变化，以阻止滑动。

### 2.3 滑动（Sliding）

物体保持接触：

$$
g=0
$$

但存在非零切向速度：

$$
v_t\neq0
$$

此时摩擦力沿反向作用，并在理想 Coulomb 模型中处于摩擦锥边界。

这些模式之间的切换，会使动力学关于状态和控制的导数出现不连续或不可微现象。

这正是今天后续所有方法的起点。

## 三、核心理论二：Signorini 接触互补约束

### 3.1 两个不能同时为正的量

定义：

- $g(q)$：物体与障碍之间的有符号接触间隙。
- $\lambda_n$：法向接触力或接触冲量，具体取决于离散化模型。

理想单侧刚体接触要求：

$$
\boxed{
g(q)\geq0
}
$$

$$
\boxed{
\lambda_n\geq0
}
$$

$$
\boxed{
g(q)\lambda_n=0
}
$$

合起来记作：

$$
\boxed{
0\leq g(q)\perp\lambda_n\geq0
}
$$

其中 $\perp$ 表示互补性（Complementarity）。

这个公式真正表达了：

- 有间隙时，不施加接触力。
- 有接触力时，接触间隙必须为零。
- 不允许刚体互相穿透。
- 接触只能推，不能无缘无故产生拉力。

注意，$g=0$ 与 $\lambda_n=0$ 可以同时成立，例如物体刚好接触但尚未产生压紧力。

### 3.2 Coulomb 摩擦锥

对于切向接触力：

$$
\lambda_t\in\mathbb R^2
$$

经典 Coulomb 模型给出：

$$
\boxed{
\|\lambda_t\|_2\leq\mu\lambda_n
}
$$

其中 $\mu$ 是摩擦系数。

如果处于粘着状态，切向接触力可以位于摩擦锥内部；如果处于非零速度滑动状态，理想最大耗散模型通常选择与滑动速度相反的边界摩擦：

$$
\boxed{
\lambda_t
=
-\mu\lambda_n
\frac{v_t}{\|v_t\|_2}
}
$$

这一表达需要假设 $v_t\neq0$。

当 $v_t=0$ 时不能直接除以速度模长，需要使用集合值摩擦定律或变分不等式处理粘着模式。

## 四、从机器人动力学推导接触冲量

普通刚体动力学可写成：

$$
M(q)\ddot q+C(q,\dot q)\dot q+g_q(q)
=
\tau+J_c(q)^\top f_c
$$

其中：

- $M(q)$：质量矩阵。
- $C(q,\dot q)\dot q$：速度相关项。
- $g_q(q)$：广义重力项，区别于接触间隙 $g(q)$。
- $\tau$：关节驱动力或力矩。
- $J_c$：接触 Jacobian。
- $f_c$：接触广义力。

在碰撞瞬间，力可能非常大，直接按连续时间力积分容易产生数值问题。

因此采用离散冲量形式：

$$
\boxed{
M(v_{k+1}-v_k)
=
h f_{\mathrm{free}}
+
J_c^\top p_c
}
$$

其中 $p_c$ 是一个时间步内的接触冲量，单位为 N·s，而不是 N。

首先计算没有接触时的自由速度：

$$
v_{\mathrm{free}}
=
v_k+hM^{-1}f_{\mathrm{free}}
$$

再加入接触冲量：

$$
\boxed{
v_{k+1}
=
v_{\mathrm{free}}
+
M^{-1}J_c^\top p_c
}
$$

这一步把接触求解转化成了一个关于冲量的约束问题。

### 4.1 得到接触空间中的线性互补问题

对于固定接触法向和无摩擦的局部近似，令：

$$
w=J_cv_{k+1}
$$

则：

$$
w=
J_cv_{\mathrm{free}}
+
J_cM^{-1}J_c^\top p_c
$$

定义：

$$
A=J_cM^{-1}J_c^\top
$$

$$
b=J_cv_{\mathrm{free}}
$$

得到：

$$
\boxed{
w=Ap+b
}
$$

配合：

$$
\boxed{
0\leq p\perp w\geq0
}
$$

这就是 Linear Complementarity Problem（LCP）的一种基本形式。

实际仿真中还可能需要加入位置间隙、时间步长、恢复系数、摩擦锥和稳定化项，因此这个表达是最简单的局部接触模型，而不是所有接触模拟器的完整方程。

## 五、数值例子：一个物体撞向桌面

设物体质量为：

$$
m=1\ \mathrm{kg}
$$

朝桌面运动的法向速度为：

$$
v_{\mathrm{free}}=-0.2\ \mathrm{m/s}
$$

正方向取远离桌面。

假设完全非弹性碰撞，不考虑其他力，并令接触 Jacobian 为 1：

$$
A=\frac1m=1
$$

$$
b=-0.2
$$

因此：

$$
w=p-0.2
$$

由于物体原本朝桌面运动，若没有法向冲量将发生不可穿透约束违反，因此接触处于激活状态：

$$
w=0
$$

于是：

$$
\boxed{
p=0.2\ \mathrm{N\cdot s}
}
$$

得到：

$$
v_{k+1}=0
$$

如果摩擦系数为：

$$
\mu=0.5
$$

则切向冲量上界：

$$
\boxed{
\|p_t\|\leq0.1\ \mathrm{N\cdot s}
}
$$

这些计算说明，接触模型不是简单地“碰到物体就加一个固定的力”，而是根据运动状态和约束计算所需冲量。

---

## 六、核心困难：为什么接触模式使梯度优化失效？

考虑上节的一维问题：

$$
w=Ap+b
$$

$$
0\leq p\perp w\geq0
$$

假设 $A>0$。

其精确解为：

$$
\boxed{
p(b)=\max\left(0,-\frac bA\right)
}
$$

也就是：

$$
p(b)=
\begin{cases}
-\dfrac bA,&b<0\\
0,&b\geq0
\end{cases}
$$

### 6.1 计算梯度

$$
\boxed{
\frac{\partial p}{\partial b}
=
\begin{cases}
-\dfrac1A,&b<0\\
0,&b>0
\end{cases}
}
$$

在：

$$
b=0
$$

处，普通导数不存在。

问题来了。

假设指尖尚未碰到杯子：

$$
b>0
$$

精确接触模型给出：

$$
p=0,\qquad
\frac{\partial p}{\partial b}=0
$$

此时一个使用梯度的规划器想增加推动杯子的接触力，但得到的局部梯度为零。

它无法通过一阶信息知道：**只要再向杯子靠近一点，就可以从分离模式切换到接触模式。**

精确硬接触与平滑替代模型的接触冲量



| 自由法向速度 b (m/s) | 硬接触冲量 | 平滑代理 ε=0.01 |
| --- | --- | --- |
| -0.4 | 0.4 | 0.4236 |
| -0.3 | 0.3 | 0.3303 |
| -0.2 | 0.2 | 0.2414 |
| -0.1 | 0.1 | 0.1618 |
| 0 | 0 | 0.1 |
| 0.1 | 0 | 0.0618 |
| 0.2 | 0 | 0.0414 |
| 0.3 | 0 | 0.0303 |
| 0.4 | 0 | 0.0236 |



教学计算：令 $A=1$，平滑模型仅用于说明梯度。它的非零分离冲量不代表真实硬接触允许隔空施力。

### 6.2 通过松弛互补条件构造有用的梯度

原互补条件：

$$
pw=0
$$

改成：

$$
\boxed{
pw=\varepsilon,\qquad \varepsilon>0
}
$$

并保持：

$$
w=Ap+b
$$

代入：

$$
p(Ap+b)=\varepsilon
$$

得到：

$$
Ap^2+bp-\varepsilon=0
$$

选择非负根：

$$
\boxed{
p_\varepsilon(b)=
\frac{-b+\sqrt{b^2+4A\varepsilon}}{2A}
}
$$

再求导：

$$
\boxed{
\frac{\partial p_\varepsilon}{\partial b}
=
\frac1{2A}
\left(
\frac b{\sqrt{b^2+4A\varepsilon}}-1
\right)
}
$$

这与硬接触模型不同：即使 $b>0$，梯度通常也不再是零。

例如：

$$
A=1,\quad b=0.1,\quad\varepsilon=0.01
$$

则：

$$
p_\varepsilon\approx0.0618
$$

$$
\boxed{
\frac{\partial p_\varepsilon}{\partial b}
\approx-0.2764
}
$$

尽管物体尚未接触，优化器现在有了一个方向：减小自由分离速度，有可能进入接触区域。

但最重要的工程边界是：

**平滑公式可以用来提供优化梯度，却不应不加区分地用于真实状态前向推进。** 否则会产生隔空接触力，导致世界模型中的物体提前运动。

这也是近年可微物理研究十分关注的 Forward Fidelity 与 Backward Informativeness 之间的权衡。

---

## 七、最新论文案例一：DiffContact

2026 年 10 月 26 日首发，11 月 2 日 v2 · KAIST

**[DiffContact: Differentiable Contact Dynamics for Policy Learning and Contact-Implicit Trajectory Optimization](<https://arxiv.org/abs/2610.35852>)**

作者：Gijeong Kim、Seungbin Oh、Dongyun Kang、Hae-Won Park。

### 7.1 论文到底创新在哪里？

刚才的单变量平滑虽然有用，但真实机器人具有三维法向和切向摩擦耦合，不能仅仅平滑一个法向冲量公式。

DiffContact 将 Signorini 法向约束、Coulomb 摩擦锥和最大耗散条件，统一表达为考虑 de Saxcé 修正的二阶锥互补问题。

论文在锥互补的中心路径上引入松弛：

$$
\boxed{
\widetilde\lambda\circ\widetilde\sigma
=
\rho e
}
$$

其中 $\circ$ 表示二阶锥的 Jordan 乘积，$e$ 是相应的单位元，$\rho>0$ 是松弛参数。它不是普通向量内积。

研究者用一次 Newton 迭代求得硬接触解附近的中心路径点，再对该平滑互补关系进行隐式微分。

这样梯度能够提供跨越分离、粘着、滑动模式的方向。

### 7.2 最关键的系统设计：前向硬接触，反向软梯度

DiffContact 的前向与反向计算

**输入状态 $x_t$、控制 $u_t$**

**前向传播**

硬接触求解

真实接触模式

状态 $x_{t+1}$

**反向传播**

锥互补中心路径

松弛接触敏感度

优化梯度

**BPTT 策略优化 / DDP 轨迹优化**

教学自绘，依据 DiffContact Figure 5 的设计思想。原论文还包含摩擦锥修正、接触敏感度与状态转移 Jacobian 等更完整模块。

作者公开了关键原始图表：

[DiffContact 官方项目：Figure 2、3、5 与真机实验视频](<https://diffcontact.github.io/>)

其中 Figure 2 展示中心路径如何从硬接触约束边界移向锥内部；Figure 3 比较精确梯度、随机平滑梯度和作者提出的平滑梯度在接触切换区域的表现；Figure 5 是完整的前向硬接触、反向平滑梯度计算框架。

这三张图尤其适合研究可微物理时精读。

### 7.3 实验一：能否比 PPO 更快学会四足步态？

DiffContact 使用自己的接触梯度，通过 BPTT 直接优化步态策略。

DiffContact + BPTT

# 108 s

约 $10^5$ 样本 · 单环境

PPO 对照

# 17.7 min

约 $10^7$ 样本 · 128 环境

作者在其特定的 trot 指令跟踪任务中，报告约 100 倍的样本量差异。PPO 在低并行数设置下未成功学得相应步态，而新方法以单环境完成训练。

但这并不证明所有机器人任务中的 BPTT 都比 PPO 样本效率高 100 倍。

因为 BPTT 已经使用物理模型提供的导数，PPO 则主要通过环境采样估计梯度；两者拥有的动力学信息不同。应将其理解为特定建模与优化条件下的系统比较，而非对强化学习方法的普遍结论。

### 7.4 实验二：接触梯度如何改善抗扰动能力？

作者在仿真中使用 40 Hz Contact-Implicit MPC，使四足机器人保持站立，同时施加持续一秒的外部拉力。



| method | 平均最大可恢复外拉力 |
| --- | --- |
| 精确梯度 | 81 N |
| 仅 Signorini 松弛 | 107 N |
| DiffContact 完整梯度 | 272 N |



来源：作者官网的 Pull Recovery 实验，八个方向的平均最大可恢复拉力。272 N / 81 N ≈ 3.36 倍，272 N / 107 N ≈ 2.54 倍。数值属于仿真接触隐式 MPC 对比，并非真机极限拉力认证。

这组消融说明：只处理法向接触的不连续性还不够，切向摩擦和完整接触模式切换同样重要。

### 7.5 真机证据

作者将训练好的策略零微调部署到一台约 45 kg 的四足机器人上，演示了 trot、pace、碎石地面行走、外部推扰恢复及低摩擦地面行走等行为。

其中低摩擦测试表面估计：

$$
\mu\approx0.25
$$

超出其训练摩擦范围，机器人仍能在间歇性打滑后继续行走。

但官网主要提供行为演示，不能从视频直接推断其在全部真实地面环境下的跌倒概率或安全保证。

---

## 八、最新论文案例二：CQDC-Warp

2026 年 10 月 15 日 · 北京大学 / Galbot / 清华大学联合研究

**[CQDC-Warp: GPU-Accelerated Differentiable Quasi-Dynamic Simulation for Contact-Rich Manipulation](<https://arxiv.org/abs/2610.21349>)**

作者：Yanchen Ding、Jiayi Chen、Jianfeng Xu、Wei Zhao、Li Yi、He Wang。

### 8.1 与 DiffContact 不同，它解决的主要瓶颈是什么？

DiffContact 强调梯度是否能跨越接触模式。

CQDC-Warp 则重点解决：**如何高效优化成百上千条灵巧操作候选轨迹，同时保留有用的接触几何与摩擦响应？**

论文采用 Convex Quasi-Dynamic Contact Dynamics（CQDC）相关模型，并扩展到 GPU 批处理及可微仿真。

Quasi-Dynamic 不等于完整刚体动力学。它使用适合其任务的近似动力学模型，代价是可能无法精确表示所有高速碰撞、惯性振荡等现象。

### 8.2 Contact-Guided 与 Contact-Implicit 的区别

在传统严格指定模式的方法中，规划器可能被告知：

“第 1–10 步粘着，第 11–15 步滑动，第 16 步分离。”

Contact-Implicit 则希望由优化过程同时决定动作与接触模式。

CQDC-Warp 采用居中的设计：**提前指定希望哪些机器人部位接触物体，但不指定具体接触点演化和模式切换时间表。**

例如：

- 预先指定食指和拇指需要参与旋转。
- 允许仿真决定实际接触几何。
- 通过软代价鼓励预期接触。
- 通过动力学求解真实摩擦响应。

这种做法牺牲了一部分完全自由的接触搜索能力，以换取更容易优化的局部规划问题。

### 8.3 可微 MPC 的目标形式

考虑一段长度为 $H$ 的控制序列：

$$
U=(u_0,\ldots,u_{H-1})
$$

在可微准动态模型上滚动：

$$
x_{k+1}=F_{\mathrm{CQDC}}(x_k,u_k)
$$

可以构造：

$$
\boxed{
\min_U
\sum_{k=0}^{H-1}
\left[
w_p\ell_{\mathrm{pose}}
+w_c\ell_{\mathrm{contact}}
+w_s\ell_{\mathrm{smooth}}
\right]
+w_T\ell_{\mathrm{terminal}}
}
$$

其中：

- $\ell_{\mathrm{pose}}$：目标物体姿态误差。
- $\ell_{\mathrm{contact}}$：期望接触几何与接触距离偏差。
- $\ell_{\mathrm{smooth}}$：速度、动作变化或其他正则。
- $\ell_{\mathrm{terminal}}$：最终任务状态代价。

这里是根据论文代价分类整理的教学形式，并非逐字照录某一条完整损失公式。

优化器通过反向传播得到：

$$
\boxed{
\nabla_UJ
=
\frac{\partial J}{\partial x_H}
\frac{\partial x_H}{\partial U}
+
\text{中间代价梯度项}
}
$$

之后执行当前最佳序列的首个控制指令，再获取新观测重新规划。

### 8.4 论文结果：17 种物体的 Allegro 手内旋转

Allegro Hand · 17,408 次仿真试验



| method | 任务成功率 |
| --- | --- |
| CFree | 73.7% |
| IMPACT | 65.2% |
| CQDC-Warp | 79.8% |



来源：论文 Table II，17 个物体，每物体 1,024 次试验。方法之间存在建模、求解和初始化假设差异，结果不应脱离协议进行泛化。

平均轨迹生成时间为：

| 方法 | 平均轨迹生成时间 |
|--------|--------|
| CFree | 21.4 s |
| IMPACT | 39.8 s |
| CQDC-Warp | **0.794 s** |

对应约 27.0 倍和 50.2 倍的平均轨迹生成时间差异。

在单张 NVIDIA RTX 4090、2,048 个并行仿真世界下，报告的前向和反向吞吐量分别为约 $2.06\times10^5$ 和 $2.25\times10^5$ world-steps/s。

但值得注意：0.794 秒仍然不是 30–50 Hz 伺服级实时控制所允许的单步规划延迟。因此高吞吐量和高频闭环控制不能直接画等号。

### 8.5 规划时域的消融非常值得学习

| 规划时域 H | 成功率 | 生成时间 |
|--------|--------|--------|
| 1 | 0.00% | 0.76 s |
| 3 | 69.39% | 1.09 s |
| 5 | **79.77%** | 1.31 s |
| 7 | 79.20% | 1.41 s |
| 9 | 78.34% | 1.74 s |

论文 Table III，该消融使用每物体 512 个并行世界的配置，与主表测时设置不同，不能将两张表的平均时间混为一谈。

这个结果非常适合结合第 030 讲的世界模型决策充分性理解：

规划太短，优化器看不到当前动作对物体未来姿态的长期影响；但规划无限加长也未必有益，因为非凸优化、模型误差和计算成本都会增加。

### 8.6 真实机器人做到什么程度？

论文还报告了 LEAP、Shadow 手、双臂和全身控制等额外实验，并将一个瓶子–桌面操作轨迹迁移到 Sharpa 灵巧手上进行真实轨迹回放。

作者使用扫描获得的物体数字模型规划，真机以 10 Hz 回放轨迹，执行时长约为模拟轨迹时长的五倍。

这表明生成轨迹具有一定物理可执行性，但不能视为已经证明同一规划器可以在真实灵巧手上实时闭环完成全部高频接触任务。

### 原始方法与实验图入口

[CQDC-Warp 原论文：可微接触求解、GPU 架构与手内旋转图表](<https://arxiv.org/abs/2610.21349>)

原始图主要包含可微准动态接触求解、不同灵巧手任务和真实轨迹回放。当前未可靠取得可直接嵌入的独立图像文件，因此本期仅提供论文原始图表入口，不以无关机械手图片冒充作者的实验架构。

---

## 九、两篇论文应当如何公平比较？

| 维度 | DiffContact | CQDC-Warp |
|--------|--------|--------|
| 核心突破 | 改善接触模式切换时的梯度 | GPU 并行可微接触规划 |
| 物理模型 | 硬摩擦接触前向求解 | 准动态接触近似 |
| 反向传播 | 完整摩擦锥的中心路径松弛 | 隐式求导与接触几何代理梯度 |
| 主要机器人 | 四足机器人 | 灵巧手、双臂与全身机器人 |
| 主要任务 | 步态学习、站立恢复、姿态优化 | 手内旋转与接触操作规划 |
| 实验边界 | 依赖动力学与梯度近似 | 依赖接触初始化和适当的准动态假设 |

两篇论文不是同一任务、同一物理模型上的直接竞争基线。

从学术方法上看，DiffContact 更关注 Gradient Fidelity 与 Forward Fidelity 的兼容问题；CQDC-Warp 更关注优化器能否在工程规模上快速处理复杂几何与大量轨迹候选。

一个研究者可能在同一个系统中同时需要这两种能力，但直接组合也会涉及不同接触求解器、约束表示、可微接口及数值稳定性问题，不能假定可以无缝拼接。

## 十、科研应用：VLA + QGF + 接触可微物理

对已有 VLA / WAM，我们可以提出一个新的研究假设：在动作块生成之后，使用物理接触梯度局部修正其接触轨迹。

设冻结 VLA 输出：

$$
A_0=\pi_\theta(o_t,l)
$$

然后在接触模型上定义：

$$
\boxed{
J(A)
=
J_{\mathrm{task}}(A)
+
\lambda_cJ_{\mathrm{contact}}(A)
+
\lambda_r\|A-A_0\|^2
}
$$

对动作块执行有限步梯度更新：

$$
\boxed{
A^{(k+1)}
=
\Pi_{\mathcal A}
\left(
A^{(k)}
-\eta\nabla_AJ(A^{(k)})
\right)
}
$$

其中 $\Pi_{\mathcal A}$ 是可行动作集合的投影或近似约束处理。

这可以理解为一种 Physics-Guided Action Refinement。

对手内旋转、插入、接触调整等任务，潜在收益包括：减少明显的穿透动作、鼓励预定接触、改善局部旋转和推力方向。

但最关键的风险也很清楚：如果仿真摩擦参数不准，梯度可能朝错误的方向引导动作。因此需要用真机接触反馈修正物理模型，而不能把可微性误认为物理真实性。

### 与 Q-Guided Flow 的互补性

QGF 通过 Critic 的价值梯度引导动作：

$$
\nabla_AQ(s,A)
$$

接触可微规划则通过物理代价梯度：

$$
\nabla_AJ_{\mathrm{physics}}(s,A)
$$

两者可以在明确尺度与约束后形成组合：

$$
\boxed{
\Delta A
=
\alpha\nabla_AQ(s,A)
-
\beta\nabla_AJ_{\mathrm{physics}}(s,A)
}
$$

这仍然是待检验的研究设计，而不是已被本讲两篇论文验证的统一方法。

需要注意价值梯度、物理梯度可能方向冲突；还必须处理单位、归一化、信任区域，以及动作更新后是否仍位于 VLA 训练数据覆盖范围内。

## 十一、建议开展的科研实验

建议先在具有可控接触状态的仿真平台上进行实验，再尝试真机。

| 组别 | 方法 | 主要研究目的 |
|--------|--------|--------|
| A | 原始 VLA / WAM | 任务基线 |
| B | VLA + 普通轨迹平滑 | 区分一般平滑收益 |
| C | VLA + 软接触代价 | 测试接触正则 |
| D | VLA + 精确硬接触梯度 | 检验零梯度问题 |
| E | VLA + 松弛接触梯度 | 检验跨模式梯度 |
| F | E + 真机物理参数更新 | 检验 Sim-to-Real 收益 |

建议重点开展以下三类诊断。

**接触模式可达性：** 统计优化器是否能够从无接触初始轨迹成功形成期望接触，避免只测试已经正确接触的轨迹。

**梯度正确性与用途：** 在远离模式边界的区域使用有限差分检查真实局部梯度；在模式切换附近分别评估优化方向是否能降低真实 rollout 代价。不要要求代理梯度在不可微点严格等于不存在的真实梯度。

**物理迁移：** 随机改变摩擦、质量、接触几何和定位误差，并固定相同的候选动作、优化步数与计算预算，测量真机成功率和接触失败类型。

最终不仅报告成功率，还需要记录接触模式切换次数、穿透深度、冲量或接触力误差、轨迹优化收敛率、总规划延迟、GPU 资源开销，以及动作执行时的力矩、速度和安全约束违反情况。

尤其要严格区分模型梯度带来的优化收益，与增加 GPU 计算预算带来的搜索收益。

## 十二、常见误区与理论边界

**误区一：接触物理可微，就代表仿真真实。** 可微性描述梯度计算能力，不等于正确建模所有真实材料、碰撞和摩擦。

**误区二：精确梯度总比平滑梯度更有利。** 对于跨接触模式的优化，精确的分段局部导数可能缺乏有用的搜索方向。

**误区三：软接触一定比硬接触好。** 软接触可能改善优化，却也可能产生不真实的穿透和隔空受力。

**误区四：准动态模型可以处理所有高速接触。** 忽略或近似惯性后，强冲击、快速弹跳与复杂瞬态行为可能预测不准。

**误区五：GPU 仿真吞吐量高就等于真机实时。** 还要考虑接触检测、优化迭代、观测传输、模型误差修正和底层控制时钟。

---

## 十三、课后思考题

**题目 1：互补约束和梯度推导**

设：

$$
A=2,\qquad b=-0.4
$$

计算硬接触解：

$$
p(b)=\max(0,-b/A)
$$

以及其对 $b$ 的局部导数。

然后令：

$$
\varepsilon=0.02
$$

计算平滑互补解：

$$
p_\varepsilon(b)=
\frac{-b+\sqrt{b^2+4A\varepsilon}}{2A}
$$

并比较两者的数值差异。

进一步讨论，当 $b$ 由负变正时，为什么平滑模型能提供跨越接触边界的方向，却可能在前向仿真中引入虚假接触冲量？

**题目 2：面向 VLA 的科研方案**

假设拥有一个冻结 $\pi_{0.5}$ 策略，当前任务是用双臂将插头插入插座。接触阶段经常出现轻微位姿偏差和摩擦卡滞。

请设计一个不修改 VLA 主干、只优化动作块接触阶段的物理修正模块，并明确：

- 需要使用完整刚体动力学还是准动态模型？
- 如何定义接触位置与目标插入方向的代价？
- 如何避免硬接触梯度在无接触初始轨迹上失效？
- 如何利用真实力/力矩数据校准模型？
- 如何证明修正收益来自接触物理，而非更高频率重规划？

## 十四、参考文献

1. Stewart &amp; Trinkle. *An Implicit Time-Stepping Scheme for Rigid Body Dynamics with Inelastic Collisions and Coulomb Friction*\. International Journal for Numerical Methods in Engineering, 1996. [经典原论文](<https://onlinelibrary.wiley.com/doi/10.1002/%28SICI%291097-0207%2819960815%2939%3A15%3C2673%3A%3AAID-NME972%3E3.0.CO%3B2-I>)
2. Posa, Cantu &amp; Tedrake. *A Direct Method for Trajectory Optimization of Rigid Bodies Through Contact*\. IJRR, 2014. [MIT 原论文档案](<https://dspace.mit.edu/entities/publication/c55ff3f4-e533-4097-a23e-c34821e3ad96>)
3. Pang, Suh, Yang &amp; Tedrake. *Global Planning for Contact-Rich Manipulation via Local Smoothing of Quasi-Dynamic Contact Models*\. IEEE T-RO, 2023.
4. Kim et al. *DiffContact: Differentiable Contact Dynamics for Policy Learning and Contact-Implicit Trajectory Optimization*\. arXiv:2610.35852，2026-11-02 v2. [官方项目、原始方法图与视频](<https://diffcontact.github.io/>)
5. Ding et al. *CQDC-Warp: GPU-Accelerated Differentiable Quasi-Dynamic Simulation for Contact-Rich Manipulation*\. arXiv:2610.21349，2026-10-15. [论文正文与实验表格](<https://www.paperpeel.com/paper/2610.21349>)
6. [北京大学 EPIC Lab：He Wang 学术履历](<https://cfcs.pku.edu.cn/english/people/faculty/hewang/index.htm>)、[清华大学 IIIS：Li Yi 学术履历](<https://iiis.tsinghua.edu.cn/en/People/Faculty/YiLi.htm>)、[KAIST：Hae-Won Park 官方履历](<https://pure.kaist.ac.kr/en/persons/hae-won-park/>)。

---

**一句话总结：** 机器人接触动力学的困难，不只是计算接触力，而是接触模式切换所造成的非光滑优化问题；现代可微物理尝试在不牺牲实际接触规律的条件下提供有用梯度，使灵巧操作、轨迹规划和策略学习能够更有效地利用物理模型。
