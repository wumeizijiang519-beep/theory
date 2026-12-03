# 第024讲｜SE(3) 流匹配与跨本体动作生成：从李群几何到灵巧手拓扑感知

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

2026 年 11 月 6 日

难度 ★★★★★  预计学习 18–22 分钟  前置：FK/IK、旋转矩阵、Flow Matching、机器人运动学

上一讲研究了动作轨迹的频率结构，特别指出：关节位置、旋转与离散夹爪动作不能全部当作普通欧氏向量处理。

今天进一步研究这个问题的几何本质：**机器人动作中的位置可以线性插值，但旋转位于非欧氏流形；不同机器人的关节空间也无法天然一一对应。**

以最近的灵巧手研究 DexGraspFlow 为案例，我们将系统推导 SO(3)/SE(3) 流匹配、运动学拓扑感知、跨本体抓取生成以及 IK 恢复。

## 一、研究动机：为什么不能直接生成关节角？

考虑两只结构不同的灵巧手：Allegro 和 ShadowHand。

即使它们都要抓取同一个杯子，它们的关节数量、关节轴方向、连杆长度和指节连接关系也不一致。

一个直接输出关节向量的策略：

$$
\pi_\theta(o)\rightarrow q\in\mathbb R^n
$$

通常与特定机器人本体绑定。更换灵巧手后，动作维度和各维度的物理含义都可能变化。

一种替代方案是**不直接生成关节，而先生成连杆在三维空间中的目标位姿**：

$$
\boxed{
\text{物体几何、手部结构}
\rightarrow
\text{目标连杆位姿}
\rightarrow
\text{逆运动学}
\rightarrow
\text{可执行关节配置}
}
$$

这种表示使不同本体能够共享部分几何抓取知识。

但它引入两个新问题：如何在正确的旋转几何空间中生成位姿，以及如何保证最终位姿符合该灵巧手的运动学结构。

## 二、SO(3) 与 SE(3)：机器人动作真正所在的空间

### 2.1 SO(3)：三维旋转群

定义：

$$
\boxed{
SO(3)=
\{R\in\mathbb R^{3\times3}\mid
R^\top R=I,\det(R)=1\}
}
$$

这里 $R$ 是旋转矩阵。

它有 9 个矩阵元素，但只有 3 个自由度，因为必须满足正交性和行列式约束。

这意味着任意两个旋转矩阵 $R_0,R_1$ 的普通线性插值：

$$
R_\tau=(1-\tau)R_0+\tau R_1
$$

**一般不是合法旋转矩阵。**

例如，将单位矩阵与绕 $z$ 轴旋转 $180^\circ$ 的矩阵直接取平均：

$$
R_0=I,\qquad
R_1=\operatorname{diag}(-1,-1,1)
$$

得到：

$$
\frac{R_0+R_1}{2}
=
\operatorname{diag}(0,0,1)
$$

这个矩阵是奇异的，根本不属于 $SO(3)$。

### 2.2 SE(3)：包含平移的刚体位姿群

一个刚体位姿由平移 $p\in\mathbb R^3$ 和旋转 $R\in SO(3)$ 共同表示：

$$
\boxed{
T=
\begin{bmatrix}
R&p\\
0&1
\end{bmatrix}
\in SE(3)
}
$$

机器人末端执行器、手掌、指节及物体，都可以通过这样的刚体变换表达。

其中位置部分属于欧氏空间，而旋转部分需要遵循李群几何。

因此，在机器人生成模型里把平移与旋转分开建模，通常比把它们无区别地作为普通实数处理更自然。

## 三、李群指数映射：如何正确插值旋转？

### 3.1 从角速度向量构造旋转

给定旋转向量 $\omega=(\omega_x,\omega_y,\omega_z)^\top$，其反对称矩阵为：

$$
[\omega]_\times=
\begin{bmatrix}
0&-\omega_z&\omega_y\\
\omega_z&0&-\omega_x\\
-\omega_y&\omega_x&0
\end{bmatrix}
$$

对于旋转角 $\theta=\|\omega\|$，矩阵指数可以使用 Rodrigues 公式计算：

$$
\boxed{
\operatorname{Exp}(\omega)
=
I+\frac{\sin\theta}{\theta}[\omega]_\times
+\frac{1-\cos\theta}{\theta^2}[\omega]_\times^2
}
$$

此处将 $\operatorname{Exp}(\omega)$ 简写为 $\exp([\omega]_\times)$。

当 $\theta$ 接近零时，要使用泰勒展开或稳定数值实现，避免直接除以极小值。

反过来，$\operatorname{Log}(R)$ 将旋转矩阵映射为局部旋转向量。

### 3.2 旋转测地线插值

给定起点 $R_0$ 和终点 $R_1$，首先计算相对旋转：

$$
\Delta\omega=
\operatorname{Log}(R_0^\top R_1)
$$

再定义插值路径：

$$
\boxed{
R_\tau=
R_0\operatorname{Exp}(\tau\Delta\omega),
\qquad \tau\in[0,1]
}
$$

在采用标准旋转角度度量，并选择主值对数的情况下，当相对旋转角小于 $\pi$ 时，它沿着最短测地线运动。

由于旋转部分始终通过指数映射构造，因此：

$$
R_\tau\in SO(3)
$$

这正是我们需要的性质。

**数值例子：从 170° 转到 −170° 应如何运动？**

![原讲义教学示意图 1](../assets/024/diagram-1.svg)

教学自绘：绕同一固定轴旋转时，未处理角度周期性的欧拉角插值可能选择错误的长路径。

直接对角度数值取平均：

$$
\frac{170^\circ+(-170^\circ)}2=0^\circ
$$

会使机械臂走一条不必要的长路径。

但对 SO(3) 使用主值对数时，相对旋转仅为 $20^\circ$，中点是等价于 $-180^\circ$ 的 $180^\circ$。

**理论边界：** 当两个旋转相差正好 $180^\circ$ 时，最短旋转轴可能不唯一，矩阵对数存在分支歧义。因此实际工程需要处理接近 $\pi$ 的数值情况。

## 四、将 Flow Matching 扩展到 SO(3)

上一讲讨论的是欧氏空间的 Flow Matching：

$$
x_\tau=(1-\tau)x_0+\tau x_1
$$

其目标速度为：

$$
u=x_1-x_0
$$

对于刚体位姿，我们可以让平移和旋转分别沿各自的参考路径演化。

### 4.1 平移与旋转的联合路径

给定连杆初始位姿 $(p_0,R_0)$ 和目标位姿 $(p_1,R_1)$：

$$
\boxed{
p_\tau=(1-\tau)p_0+\tau p_1
}
$$

$$
\boxed{
R_\tau=R_0\operatorname{Exp}
\left(\tau\operatorname{Log}(R_0^\top R_1)\right)
}
$$

其参考速度为：

$$
u^p=p_1-p_0
$$

$$
u^\omega=\operatorname{Log}(R_0^\top R_1)
$$

这里的 $u^\omega$ 表示右平凡化的局部角速度坐标，单位是每单位 Flow 时间的弧度。

在这条测地线参考路径上：

$$
\dot R_\tau=R_\tau[u^\omega]_\times
$$

这与刚体旋转运动学完全一致。

### 4.2 训练一个 SE(3) 速度场

对于第 $i$ 条连杆，令神经网络输出：

$$
v_\theta(\mathcal T_\tau,\tau,c)_i
=
(\hat u_i^p,\hat u_i^\omega)
$$

其中 $c$ 是物体几何、灵巧手几何及结构条件。

可以使用：

$$
\boxed{
\mathcal L_{\mathrm{FM}}
=
\frac1{\sum_i m_i}
\sum_i m_i
\left[
\lambda_p\|\hat u_i^p-u_i^p\|^2
+
\lambda_R\|\hat u_i^\omega-u_i^\omega\|^2
\right]
}
$$

$m_i\in\{0,1\}$ 表示当前连杆是否有效。不同灵巧手的连杆数量不一致，因此可以通过 padding 和有效连杆掩码实现批量训练。

$\lambda_p,\lambda_R$ 分别控制平移和旋转损失的权重。两者单位不同，必须谨慎选择尺度，不能简单认为数值相等就代表物理重要性相等。

### 4.3 推理时如何保证旋转始终合法？

令积分步长为 $\Delta\tau$，采用一阶欧拉更新：

$$
p_{k+1}=p_k+\Delta\tau\hat u_k^p
$$

$$
\boxed{
R_{k+1}
=
R_k\operatorname{Exp}(\Delta\tau\hat u_k^\omega)
}
$$

只要初始 $R_0\in SO(3)$，数值指数映射正确，就能保持合法的旋转矩阵结构。

这就是李群积分相对于直接更新九个旋转矩阵元素的核心优势。

不过，这只保证**每个旋转矩阵合法**，并不保证所有连杆的目标位姿彼此符合关节约束。后者仍然需要运动学恢复。

## 五、为什么还需要运动学拓扑？

假设灵巧手有多个连杆，分别通过关节连接成一棵运动学树。

两个指节可能在三维空间里距离很近，但分别属于食指和中指不同的分支。

空间距离不能告诉模型这些连杆是否通过某个关节直接连接，也无法确定它们的相对运动约束。

**DexGraspFlow 原论文 Figure 3：运动学拓扑距离**

## DexGraspFlow — Original Figure 3

App source (HTML and JavaScript)

![DexGraspFlow Figure 3 original illustration of URDF-derived hand kinematic topology and topological distance matrix](<https://arxiv.org/html/2610.26962v1/topo_cropped_final.png>)

作者原图：Zhou et al., arXiv:2610.26962v1, Figure 3。[查看原始高清图](<https://arxiv.org/html/2610.26962v1/topo_cropped_final.png>)。图中黄色、绿色与橙色节点表示不同类别的连杆，蓝色为手掌节点。

### 5.1 从 URDF 提取拓扑距离

从 URDF 构建物理连杆图：

$$
\mathcal G=(\mathcal V,\mathcal E)
$$

其中每个物理连杆作为节点，关节连接关系作为边。

定义：

$$
\boxed{
d_{ij}^{\mathrm{topo}}
=
\operatorname{ShortestPath}_{\mathcal G}(i,j)
}
$$

它不是两个连杆中心之间的欧氏距离，而是它们在运动学树中的最短路径边数。

例如两个指节可能只相距 1 cm，但它们经手掌连接，需要经过 4 条运动学边：

$$
d_{ij}^{\mathrm{spatial}}=0.01\ \mathrm m,
\qquad
d_{ij}^{\mathrm{topo}}=4
$$

另两个指节可能在空间中距离 5 cm，却直接相连：

$$
d_{ij}^{\mathrm{spatial}}=0.05\ \mathrm m,
\qquad
d_{ij}^{\mathrm{topo}}=1
$$

可见几何接近与运动学接近是两个不同概念。

### 5.2 用拓扑距离修正 Attention

将拓扑距离离散嵌入：

$$
b_{ij,a}^{\mathrm{topo}}
=
E_{\mathrm{topo},a}
\left(
\operatorname{clip}(d_{ij}^{\mathrm{topo}},0,d_{\max})
\right)
$$

其中 $a$ 为注意力头索引。

在连杆之间的注意力分数中，加入几何和拓扑偏置：

$$
\boxed{
\ell_{ij,a}=
\frac{q_{i,a}^{\top}k_{j,a}}{\sqrt{d_a}}
+
\mu_a b_{ij,a}^{\mathrm{geo}}
+
g_a b_{ij,a}^{\mathrm{topo}}
}
$$

随后执行 Softmax。

于是模型在计算连杆关系时，不仅使用视觉与几何特征，还明确知道两个连杆在机械结构中相隔多远。

这并不等于完全理解了关节限制：拓扑最短路径没有直接编码转轴方向、连杆质量、摩擦和接触动力学，所以仍需要几何条件与 IK 约束补充。

---

## 六、最新论文案例：DexGraspFlow

2026 年 10 月 18 日首次提交 · arXiv 预印本 · 南洋理工大学 MARS Lab / 珞石机器人

**[DexGraspFlow: Topology-Aware SE(3) Flow Matching for Cross-Embodiment Dexterous Grasp Generation](<https://arxiv.org/abs/2610.26962>)**

作者 Bin Zhou、Boyu Ma、Xinyu Zhou、Jiahua Dong、Chuhao Zhou、Yizhou Liu、Hao Wan、Jianfei Yang。

### 6.1 作者原始方法架构图

## DexGraspFlow — Original Figure 1

App source (HTML and JavaScript)

![Original Figure 1 DexGraspFlow: geometry encoding, URDF kinematic topology, dual-stream DiT, SE(3) flow integration and inverse kinematics](<https://arxiv.org/html/2610.26962v1/overview2_cropped.png>)

原始方法图：Zhou et al., arXiv:2610.26962v1, Figure 1。[查看作者高清原图](<https://arxiv.org/html/2610.26962v1/overview2_cropped.png>)。

整个方法可以理解为三个阶段。

**第一阶段：建立几何和结构表示。** 输入物体点云、各连杆的局部点云与参考位姿，并从 URDF 提取运动学拓扑距离矩阵。

**第二阶段：条件 SE(3) Flow Matching。** 双流 DiT 分别建模连杆与连杆之间的协调，以及连杆与物体之间的几何交互，联合预测每个连杆的平移和旋转速度。

**第三阶段：从生成位姿恢复关节。** 数值积分得到目标连杆位姿，然后通过批量 IK 求解机器人腕部和手指关节配置。

### 6.2 为什么必须进行 IK？

生成模型可能对两个指节分别预测完全合法的 SE(3) 位姿，但这些位姿未必能够由真实手部的关节同时实现。

例如，一根两节手指长度分别为 6 cm 和 4 cm，指尖到根部的最大理论伸展距离只有 10 cm。

如果生成模型要求指尖距离根部 12 cm，那么即使指尖位姿矩阵本身完全合法，也不存在满足该位置的关节角。

IK 可以求解：

$$
\boxed{
q^*=
\arg\min_{q}
\sum_i
\left[
w_{p,i}\|p_i(q)-\hat p_i\|^2
+
w_{R,i}
\left\|
\operatorname{Log}\left(\hat R_i^\top R_i(q)\right)
\right\|^2
\right]
}
$$

其中 $p_i(q),R_i(q)$ 由 FK 计算；$\hat p_i,\hat R_i$ 是生成目标。

真实系统还需要关节上下限、碰撞、安全裕度及执行器约束。

**注意：IK 最小化残差不代表残差一定为零，也不代表生成抓取具有稳定的接触力。**

## 七、论文实验：跨本体泛化效果如何？

### 7.1 三种灵巧手上的抓取成功率

论文使用 Barrett、Allegro 和 ShadowHand 三种灵巧手，在 30 个物体–手组合上，每组评估 100 个候选抓取，总共 3,000 次仿真测试。

其稳定抓取判据是在 Isaac Gym 中施加六个方向的外力扰动，观察物体最终位移是否超过 2 cm。

无方向条件抓取成功率：与 TRO-Grasp 对照



| hand | TRO-Grasp | DexGraspFlow |
| --- | --- | --- |
| Barrett | 92.4% | 92.1% |
| Allegro | 93.3% | 98.4% |
| ShadowHand | 98.1% | 95.5% |



依论文 Table 1 重绘；与论文原始图片不同。

平均仿真成功率

# 95.33%

平均单样本生成延迟

# 0.132 s

相对 TRO-Grasp 延迟降低

# 约 49%

需要准确理解这些结果。

DexGraspFlow 的平均成功率比 TRO-Grasp 的 94.60% 高出 **0.73 个百分点**，但并非所有灵巧手都占优：在 Barrett 和 ShadowHand 上，它的成功率略低于 TRO-Grasp，优势主要来自 Allegro。

延迟比较在 RTX 5090 上进行，包含模型推理和预编译 Pyroki IK，但不包含物理仿真，也不能直接等同于机器人执行完整抓取所需时间。

### 7.2 真正关键的实验：移除手指后还能否泛化？

论文构造了七种缺失手指的拓扑变体，不进行重新训练和微调。

| 方法 | 七种缺指变体平均成功率 |
|--------|--------|
| DRO-Grasp | 53.11% |
| TRO-Grasp | 20.47% |
| **DexGraspFlow** | **88.74%** |

每种方法总共测试 7,000 次仿真抓取。对于这些经过指定方式构造的缺指变体，拓扑感知模型表现出明显优势。

这是比总体成功率提升 0.73 个百分点更有研究说服力的结果，因为它直接测试了结构改变后的适应能力。

不过，**缺指泛化不等于对任意未知灵巧手完全零样本泛化**。新增关节类型、不同传动结构或全新自由度布局，仍可能超过已有训练分布。

### 7.3 拓扑偏置消融


| setting | 平均抓取成功率 |
| --- | --- |
| 无偏置 | 86.63% |
| 仅几何 | 89.7% |
| 仅拓扑 | 92.73% |
| 几何+拓扑 | 95.33% |



依原论文 Table 4 重绘，三种灵巧手平均结果。

在相同的网络结构和任务评估下，加入拓扑偏置后的提升较为明显。

论文还测试了 1、5、10、15、20 步 ODE 积分。平均成功率在 1 步时为 62.47%，5 步提高到 94.70%，10 步达到 95.33%，继续增加步数并没有带来单调提升。这提醒我们：生成模型中的积分步数存在性能与延迟权衡，不是越多越好。

### 7.4 方向控制与真机验证

作者允许在推理阶段指定手掌接近方向，通过 SO(3) 切空间中的旋转修正引导抓取。

在六方向条件实验中，方向引导后的平均成功率为 86.69%，平均手掌方向误差为 13.92°；TRO-Grasp 对应为 73.75% 和 38.38°。

提高方向引导权重还能降低角度误差，但过强引导会损害抓取稳定性。

真机方面，作者使用珞石轮式双臂机器人与 Linker Hand L20Lite，在 10 个训练时未见物体上执行 100 次抓取，成功 91 次。

需要注意，真机使用的是**针对部署手型训练的模型**，并非直接把三种仿真灵巧手的统一模型零样本转移到该真机。

---

## 八、机器人科研中的实现启示

### 8.1 与异构灵巧手遥操作有什么关系？

在异构手套与灵巧手的动作重定向中，一条合理的几何管线是：

**手套传感器读数**

**人手 FK / 指尖位姿重建**

恢复人手在统一坐标系中的几何状态

**任务空间映射 / 尺度与姿态约束**

处理人手与机械手几何和关节差异

**目标灵巧手 IK + 关节安全约束**

**机械手执行与反馈**

教学性遥操作重定向流程，并非 DexGraspFlow 作者提出的手套控制系统。

人手 FK 的作用，是从传感器和人手运动学模型恢复具有明确几何意义的位姿；机械手 IK 则负责在不同机构上实现这些目标。

DexGraspFlow 进一步提供了一种学习型补充：可以将连杆几何和拓扑结构作为条件，学习不同机械手在抓取任务中的空间配置，而不是只依赖人工比例映射。

但是它生成的是抓取配置，**不等同于已经实现了连续、低延迟、力反馈安全的手套遥操作**。

### 8.2 对 VLA 和 WAM 的启示

在 VLA / WAM 中，若动作包含平移和姿态，建议区分以下层次：

| 层次 | 主要约束 | 合适的处理 |
|--------|--------|--------|
| 动作几何 | 旋转是否合法 | SO(3) / SE(3) 表示与积分 |
| 机器人运动学 | 关节是否可实现 | FK、IK、关节限位 |
| 环境接触 | 是否碰撞、滑动或失稳 | 接触模型、仿真或传感反馈 |
| 长时序决策 | 当前动作是否有利于后续任务 | World Model、Critic、Memory |

这也意味着：**使用 SE(3) 不等于模型自动具备 SE(3)-Equivariance（等变性）**。

严格的等变性要求，当输入场景受到坐标变换 $G$ 时，预测动作或位姿也按照相应的群作用变换。例如，对位姿预测函数：

$$
f(G\cdot o)=G\cdot f(o)
$$

DexGraspFlow 的方法核心是 SE(3) 流形上的位姿生成和拓扑条件建模。是否具有严格的坐标变换等变性，需要额外检查模型结构或通过群变换测试验证。

## 九、建议开展的科研实验

如果基于现有机器人动作数据开展相关研究，可以优先进行三个消融。

**实验 A：旋转表示对训练稳定性的影响。** 固定数据、视觉编码器、动作空间和参数预算，分别比较欧拉角回归、6D 旋转表示、四元数表示和 SO(3) 流形生成。报告测地线旋转误差、训练曲线、动作连续性与最终任务成功率。

**实验 B：几何信息与结构信息的独立贡献。** 使用相同的连杆点云与运动学树，分别去除空间相对关系、拓扑距离以及二者组合。除成功率外，单独报告不同灵巧手、不同指节缺失与新物体上的表现。

**实验 C：生成位姿与 IK 可执行性之间的差距。** 记录生成连杆位姿的 IK 拟合残差、关节限位违反次数、碰撞比例、可达性以及最终抓取成功率。

一个特别值得研究的问题是：能否让生成模型在训练时意识到目标连杆位姿的可达性，而不是在输出后完全依赖 IK 修正？

可以探索：

$$
\mathcal L=
\mathcal L_{\mathrm{FM}}
+
\lambda_{\mathrm{kin}}\mathcal L_{\mathrm{kin}}
+
\lambda_{\mathrm{contact}}\mathcal L_{\mathrm{contact}}
$$

但这里的运动学损失和接触损失必须有可微、可校准的定义。直接添加符号项不能保证优化成功。

## 十、常见误区与理论边界

**误区一：旋转用三个数字表示，就能直接线性插值。** 三维参数化不等于欧氏几何，必须考虑角度周期、奇异点或合法旋转投影。

**误区二：生成的连杆位姿都属于 SE(3)，就符合机器人运动学。** 每条连杆单独合法，不代表这些连杆之间的相对约束可实现。

**误区三：拓扑距离越小，注意力权重必须越大。** 拓扑距离是输入先验，具体注意力偏置通过训练学习，并不必然随距离单调变化。

**误区四：IK 解算成功就代表抓取稳定。** IK 只解决几何配置问题，抓取还取决于接触位置、摩擦、法向力、驱动限制和外部扰动。

**误区五：跨本体抓取生成等于通用灵巧操作。** 静态抓取配置与连续的手内重定位、旋转物体、工具使用仍有明显区别。

## 十一、课后思考题

**题目 1（数学推导）**

给定：

$$
R_0=R_z(45^\circ),\qquad R_1=R_z(135^\circ)
$$

请使用 SO(3) 指数和对数映射，计算 $\tau=0.25,0.5,0.75$ 时的旋转姿态，并验证：

$$
R_\tau^\top R_\tau=I,\qquad \det R_\tau=1
$$

**题目 2（科研设计）**

假设两只灵巧手的指尖在某一时刻具有几乎相同的空间位置，但关节树连接关系不同。请设计一组对照实验，证明单纯依赖指尖位置的策略是否能够泛化，以及加入 URDF 拓扑信息后能否改善可执行性与抓取稳定性。

## 十二、参考文献

1. Solà et al. *A Micro Lie Theory for State Estimation in Robotics*\. 2018. [李群机器人状态估计基础](<https://arxiv.org/abs/1812.01537>)
2. Zhou et al. *On the Continuity of Rotation Representations in Neural Networks*\. CVPR 2019. [神经网络旋转表示](<https://arxiv.org/abs/1812.07035>)
3. Chen &amp; Lipman. *Flow Matching on General Geometries*\. ICLR 2024. [非欧氏空间 Flow Matching](<https://arxiv.org/abs/2302.03660>)
4. Zhou et al. *DexGraspFlow: Topology-Aware SE(3) Flow Matching for Cross-Embodiment Dexterous Grasp Generation*\. arXiv, 2026-10-18. [最新论文及完整实验](<https://arxiv.org/abs/2610.26962>)
5. [DexGraspFlow 作者项目主页](<https://zhoubin818.github.io/DexGraspFlow/>)

---

**一句话总结：** SE(3) 流匹配解决了机器人抓取位姿生成中的旋转几何问题；运动学拓扑让模型理解不同连杆如何连接，而 IK 将生成的空间配置恢复为可执行关节动作。三者结合，才为跨本体灵巧操作提供了更合理的生成式表示。
