# 第034讲｜在线系统辨识与物理隐变量：机器人如何通过少量交互适应未知物体动力学？

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 16 日

难度 ★★★★★  建议学习 20–25 分钟  前置：机器人动力学、贝叶斯估计、梯度优化、Diffusion Policy、World Model

上一讲研究了鲁棒世界模型：当机器人不知道真实动力学时，如何在合理的不利未来下选择动作。

今天进一步研究一个不同的问题：**能否在实际操作过程中，根据动作产生的真实后果，逐渐推断当前物体的隐藏物理属性，并让已有策略及时适应？**

例如，机器人抓起两个外观完全相同的工具盒。其中一个的配重位于左侧，另一个位于右侧。单凭 RGB 图像无法判断重心，但机器人第一次提起盒子之后，就可以通过倾斜方向和接触反馈推断重量分布，再调整抓取位置。

这正是在线系统辨识（Online System Identification）与物理隐变量适应（Latent Dynamics Adaptation）关注的问题。

本讲结合两篇近期真实论文：

- 2026 年 11 月 4 日的 [Online Adaptation to Latent Physical Properties for Learning from Demonstration](<https://arxiv.org/abs/2611.06118>)，研究如何让 Diffusion Policy 通过在线预测误差调整重抓取和接触位置。
- 2026 年 10 月 15 日的 [T2-z: Test-Time Optimization of Environment Latents for Robotic World Models](<https://arxiv.org/abs/2610.22364>)，研究如何冻结大型视频世界模型，只优化紧凑环境隐变量以适应陌生动力学。

## 一、研究背景：相同图像可能对应不同物理世界

设机器人观测为：

$$
o_t=(I_t,q_t,\dot q_t)
$$

动作命令为：

$$
a_t
$$

如果只依赖可见信息，世界模型通常学习：

$$
p(s_{t+1}\mid o_t,a_t)
$$

但真实状态转移还受到隐藏物理参数影响：

$$
\boxed{
s_{t+1}=F(s_t,a_t,\theta)+\epsilon_t
}
$$

其中 $\theta$ 可能包含物体质量、质心、摩擦系数、接触刚度、驱动器增益或其他环境参数，$\epsilon_t$ 表示未建模扰动。

当 $\theta$ 不同，完全相同的动作可能产生不同结果。

相同动作，不同质心，产生不同的转动趋势

教学自绘。橙点为质心位置。右图示意当重力作用线偏离支撑点时产生转矩；实际转动还取决于抓取约束、惯量和接触力。

因此，“模型不知道物理参数”与“模型预测存在随机误差”不是一回事。

我们希望从一系列交互中恢复对控制有用的物理信息：

$$
\boxed{
\hat\theta_t
=
\mathcal E(o_{0:t},a_{0:t-1})
}
$$

而不是每遇到新物体就重新训练一套 VLA。

---

## 二、核心理论一：在线系统辨识究竟在估计什么？

传统系统辨识先假设物理模型的结构已知，再估计未知参数。

例如一个简化的一维运动模型：

$$
\boxed{
x_{t+1}=x_t+\theta u_t+\epsilon_t
}
$$

其中：

- $x_t$：物体位置。
- $u_t$：机器人输入。
- $\theta$：未知的有效运动响应系数。
- $\epsilon_t$：观测噪声或未建模误差。

若物体更容易推动，$\theta$ 较大；若物体较难推动，$\theta$ 较小。

这是一种教学近似，不是完整的刚体接触动力学。

对于给定动作和观测，可以写：

$$
y_t=x_{t+1}-x_t
$$

$$
\boxed{y_t=\phi_t^\top\theta+\epsilon_t}
$$

在线系统辨识的目标，就是随着新数据到来不断更新 $\hat\theta_t$。

### 2.1 从最小二乘到贝叶斯参数更新

假设：

$$
\theta\sim\mathcal N(\mu_0,P_0)
$$

同时：

$$
y_t\mid\theta\sim
\mathcal N(\phi_t^\top\theta,R)
$$

这里 $P_0$ 表示参数先验协方差，$R$ 是观测噪声协方差，均假设已知。

根据高斯条件分布，可以得到：

$$
\boxed{
K_t=
P_{t-1}\phi_t
\left(
R+\phi_t^\top P_{t-1}\phi_t
\right)^{-1}
}
$$

$$
\boxed{
\mu_t=
\mu_{t-1}
+
K_t
(y_t-\phi_t^\top\mu_{t-1})
}
$$

$$
\boxed{
P_t=
(I-K_t\phi_t^\top)P_{t-1}
}
$$

这是静态参数、线性高斯观测假设下的递推贝叶斯估计形式，与递推最小二乘（RLS）有密切关系。

其中最关键的是创新项：

$$
\boxed{
e_t=y_t-\phi_t^\top\mu_{t-1}
}
$$

它表示真实结果与预测结果之间的差异。

**系统辨识的核心思想就是：使用动作后果中的预测误差，修正对未知动力学的认识。**

## 三、一个完整数值例子：只推动一次，就能更新动力学估计

假设机器人此前认为：

$$
\theta\sim\mathcal N(1,1)
$$

于是先验均值：

$$
\mu_0=1
$$

先验方差：

$$
P_0=1
$$

机器人施加：

$$
u=0.2
$$

根据先验预测位移：

$$
\hat y=1\times0.2=0.2
$$

但真实物体只移动：

$$
y=0.12
$$

假设观测噪声方差：

$$
R=0.01
$$

于是：

$$
K=
\frac{1\times0.2}
{0.01+0.2^2\times1}
=4
$$

更新均值：

$$
\mu_1=
1+4(0.12-0.20)=0.68
$$

更新方差：

$$
P_1=(1-4\times0.2)\times1=0.2
$$

辨识前

# 1.00

响应系数均值

辨识后

# 0.68

更新后的均值

后验方差

# 0.20

由 1.00 降低

辨识之后，机器人意识到物体比原本预测的更难推动。

但单次观测无法证明原因一定是质量增加或摩擦增加。两种物理变化都可能产生类似的位移结果。

这引出了更重要的问题：**可辨识性（Identifiability）。**

## 四、核心理论二：什么情况下物理参数根本无法被辨识？

假设模型不仅包含有效推动系数，还包含静摩擦与质量等多个未知参数：

$$
\theta=
\begin{bmatrix}
m\\
\mu
\end{bmatrix}
$$

一个观测结果可能同时受到两者影响：

$$
y_t=F(a_t;m,\mu)
$$

如果不同参数组合产生完全相同的响应，则仅凭当前观测无法判断真正的参数组合。

局部线性化：

$$
y_t\approx
F(a_t;\hat\theta)
+
J_{\theta,t}(\theta-\hat\theta)
$$

其中：

$$
J_{\theta,t}
=
\frac{\partial F}{\partial\theta}
$$

若观测噪声协方差为 $R_t$，可构造信息矩阵：

$$
\boxed{
\mathcal I_T(\theta)
=
\sum_{t=1}^{T}
J_{\theta,t}^\top
R_t^{-1}
J_{\theta,t}
}
$$

当信息矩阵在某些方向上接近奇异时，意味着这些参数组合难以从已有数据中区分。

例如始终以同一个方向、同一个力度推动物体，可能无法同时区分摩擦变化和质心偏移；改变推动方向与接触位置，才可能获得更充分的信息。

这与第 031 讲的主动感知存在联系，不过今天关注的不是通过改变相机视角获取信息，而是通过**动力学响应**识别隐藏物理性质。

并非所有操作都能提供有效辨识信号。非常轻微的动作可能几乎没有物体位移，过大的动作又可能使物体失稳，因此需要在信息价值与接触安全之间权衡。

---

## 五、从显式参数走向物理隐变量

现代机器人学习不一定显式估计：

$$
(m,\mu,I,k,\ldots)
$$

因为真实接触模型非常复杂，而且部分参数并不容易从有限观测中独立辨识。

一种替代方式是直接学习低维隐变量：

$$
\boxed{
d\in\mathbb R^k
}
$$

然后使用它来条件化动力学模型：

$$
\boxed{
\hat s_{t+1}
=
F_\theta(s_t,a_t,d)
}
$$

如果 $d$ 能够预测当前物体对动作的响应，就可以把它用于控制。

但要特别区分：

$$
d\neq
\begin{bmatrix}
m\\
\mu
\end{bmatrix}
$$

学习得到的 latent 并不必然对应某个具有明确物理单位的参数。

例如，一维 latent 可能同时编码质心位置、接触刚度和训练场景中的其他相关因素。

因此它应该被理解为**面向预测与控制的物理表征**，而不是自动获得的真实物理参数测量值。

## 六、潜变量如何根据预测误差在线更新？

令当前物理隐变量估计为：

$$
\hat d_t
$$

冻结动力学模型参数 $\theta^*$，使用实际观察到的转移构造损失：

$$
\boxed{
\mathcal L_t(d)
=
\frac12
\left\|
y_{t+1}^{\mathrm{obs}}
-
F_{\theta^*}(s_t,a_t,d)
\right\|_{R^{-1}}^2
}
$$

这里 $R\succ0$ 表示观测误差权重，$\|v\|_{R^{-1}}^2=v^\top R^{-1}v$。

若：

$$
e_t(d)=
y_{t+1}^{\mathrm{obs}}
-
F_{\theta^*}(s_t,a_t,d)
$$

并令：

$$
J_d=\frac{\partial F_{\theta^*}}{\partial d}
$$

则：

$$
\boxed{
\nabla_d\mathcal L_t
=
-J_d^\top R^{-1}e_t
}
$$

因此可以直接执行：

$$
\boxed{
\hat d_{t+1}
=
\hat d_t-\eta\nabla_d\mathcal L_t(\hat d_t)
}
$$

这是一种 Test-Time Latent Optimization。

其优势是主干网络和策略参数都可以冻结，只更新少量隐变量。

与重新训练数亿甚至数十亿参数的 VLA 相比，优化一个低维 $d$ 的可训练参数数量明显更少。但最终时延仍取决于动力学网络的前向、反向计算及所需优化步数。

### 为什么要限制更新幅度？

当当前观测被遮挡、传感器出现异常或世界模型预测本身不可靠时，预测误差可能非常大。

若完全依赖该误差修改 $d$，可能发生隐变量漂移。

一个研究性改进是加入时间先验：

$$
\boxed{
\mathcal L_t^{\mathrm{reg}}(d)
=
\mathcal L_t(d)
+
\frac{\lambda}{2}
\|d-\hat d_{t-1}\|_2^2
}
$$

它假设物理属性在相邻控制周期中通常不会发生剧烈变化。

但如果机器人突然换了一个物体或抓取方式发生重大变化，这个假设也可能失效，需要重新初始化或切换环境隐变量。

---

## 七、最新论文案例一：基于示教的在线物理属性适应

2026 年 11 月 4 日 · arXiv 预印本

**[Online Adaptation to Latent Physical Properties for Learning from Demonstration](<https://arxiv.org/abs/2611.06118>)**

作者 Kotaro Kajitsuka、Masaki Murooka、Fumio Kanehiro，来自筑波大学及日本 AIST 相关机器人研究团队。

### 7.1 作者原始 Figure 1：机器人怎样从第一次接触中学习？

## 论文原始 Figure 1

App source (HTML and JavaScript)

![Original Figure 1 from Kajitsuka et al. 2026 showing adaptive teleoperation demonstrations, latent dynamics and policy learning, and online adaptation after unexpected object response](<https://arxiv.org/html/2611.06118v1/figures/ConceptNew.png>)

原图来源：Kajitsuka et al., arXiv:2611.06118v1, Figure 1。[查看作者原始高清图](<https://arxiv.org/html/2611.06118v1/figures/ConceptNew.png>)。

论文的核心流程分为三个阶段。

**第一阶段：收集具有适应行为的示教。** 操作者并不知道物体的实际重心，先执行初始抓取；如果物体倾斜，就放下物体，再改变抓取位置。

**第二阶段：学习物理隐变量与模仿策略。** 同一批示教既用于训练动力学预测器，也用于训练根据隐变量调整动作的 Diffusion Policy。

**第三阶段：真机在线更新。** 机器人执行动作并观察后果，通过预测误差更新物理隐变量，然后条件化已冻结的策略继续操作。

这与普通 Diffusion Policy 的主要区别在于：策略不只接收当前图像和本体状态，还接收从更早接触经验中估计出的物理属性表示。

### 7.2 论文具体使用什么模型？

论文首先用 VAE 将图像压缩为九维特征：

$$
z_t=E_{\mathrm{VAE}}(I_t)
$$

对每种训练物体 $i$，学习一个共享的物理隐变量：

$$
d_i^*
$$

然后训练多步动力学模型：

$$
\boxed{
\hat y_{t+1:t+H}
=
f_\theta
(
z_{t-1:t},
p_{t-1:t},
a_{t:t+H-1},
d_i
)
}
$$

其中 $p_t$ 为本体状态，$H=14$ 是预测时域。箱体推动任务还将腕部六维力/力矩信息纳入预测目标。

训练目标为：

$$
\boxed{
\mathcal L_{\mathrm{dyn}}
=
\operatorname{MSE}(\hat z,z)
+
\lambda_w\operatorname{MSE}(\hat w,w)
}
$$

随后，将学到的 $d_i^*$ 作为条件训练 Diffusion Policy：

$$
\boxed{
\pi_\psi(A_t\mid o_t,d_i^*)
}
$$

部署时使用：

$$
\hat d_{t+1}
=
\hat d_t-\eta\nabla_d
\mathcal L_{\mathrm{dyn}}(\theta^*,\hat d_t)
$$

再根据更新后的物理表征生成下一动作。

### 7.3 作者原始 Figure 2：训练与部署结构

## 论文原始 Figure 2

App source (HTML and JavaScript)

![Original Figure 2 online latent physics estimation, VAE feature dynamics model and Diffusion Policy conditioned on implicit dynamics parameter](<https://arxiv.org/html/2611.06118v1/figures/ProposedPipeline.png>)

原图来源：Kajitsuka et al., Figure 2。[查看高清方法图](<https://arxiv.org/html/2611.06118v1/figures/ProposedPipeline.png>)。

这里有两个容易忽略的工程细节。

首先，作者的真实操作任务主要让物体重量分布沿一维变化，因此使用的是**标量物理隐变量**，并没有证明这种表征足以处理三维质心、复杂惯量与摩擦系数的联合变化。

其次，在线阶段冻结 VAE、动力学模型与 Diffusion Policy；更新的是物理隐变量，而不是重新微调整个动作生成器。

## 八、实验结果：在线物理隐变量真的改善了真机成功率吗？

论文在 UFACTORY xArm7 真机以及 UR5e 仿真平台上，评估了三个任务。

### 8.1 真机软袋放置

机器人要将带有隐藏配重的软袋放进指定框架。如果质心偏移，机器人可能需要放下并重新抓取。

标准 Diffusion Policy

# 40.7%

11/27 次成功

物理隐变量条件策略

# 66.7%

18/27 次成功 · +26.0 pp

每个训练种子评估 9 次，合计三个种子。该结果显示物理表征能帮助机器人根据重心变化调整重抓取行为。

不过，测试使用的是示教中出现过的三种质心配置，因此不能将其解释为对任意新物体重量分布的零样本泛化。

### 8.2 真机箱体推动

这个任务要求机器人把箱子推到指定位置，同时避免因为施力点不合适而发生明显旋转。

真实机器人箱体推动 · 成功率

## 论文原始 Figure 5

App source (HTML and JavaScript)

![Original paper Figure 5 comparing Diffusion Policy, latent physical property adaptation and dynamics retraining for real-world pouch placement and box pushing](<https://arxiv.org/html/2611.06118v1/figures/RealRobotSuccessRate.png>)

论文原始 Figure 5：Pouch Placement 与 Box Pushing。误差线为作者报告的近似 Wilson 区间。[查看原始图表](<https://arxiv.org/html/2611.06118v1/figures/RealRobotSuccessRate.png>)。

箱体推动的整体结果为：

| 方法 | 成功次数 | 成功率 |
|--------|--------|--------|
| 标准 DP | 32/66 | 48.5% |
| 物理隐变量条件策略 | 33/66 | 50.0% |
| 额外 Rollout 后重新训练动力学模型 | 43/66 | **65.2%** |

这里最关键的是，**只加入隐变量并没有大幅提高箱体推动的整体成功率**。

作者进一步收集了自主执行的成功与失败轨迹，将它们用于重新训练 VAE 和动力学模型，同时保持策略权重不变，才获得明显改善。

这提示一个重要结论：

$$
\boxed{
\text{隐变量适应能力}
\leq
\text{动力学模型可解释的变化范围}
}
$$

这个不等式是教学上的能力边界表述，不是论文提出的数值定理。其含义是，如果世界模型本身无法正确预测当前物理响应，那么仅优化 latent 也很难准确推断隐藏条件。

### 8.3 仿真横杆水平抓取

该任务需要机器人抓起一根质心可能偏移的横杆，并保持水平。论文对比了普通 DP、长历史 DP 和两种物理隐变量模型。

Horizontal Lifting · 仿真成功率

| 方法 | 已见质心 | 未见质心 | 总体 |
|--------|--------|--------|--------|
| 标准 DP | 85.6% | 21.7% | 49.0% |
| DP · 16 步历史 | 85.6% | 6.7% | 40.5% |
| 隐变量 · 状态模型 | 96.7% | 30.0% | 58.6% |
| 隐变量 · 图像模型 | 92.2% | 32.5% | 58.1% |

数据来源：论文 Table II；三次训练随机种子的平均成功率。

实验表明，简单增加历史帧数并未改善这个任务，甚至在未见质心配置上明显变差。

但物理隐变量方法对未见质心的成功率仍只有约 30%，说明**能在训练分布附近进行在线修正，不等于获得了对任意陌生物理参数的强泛化能力**。

---

## 九、最新论文案例二：T2-z——冻结视频世界模型，只更新环境隐变量

2026 年 10 月 15 日 · arXiv 预印本

**[T2-z: Test-Time Optimization of Environment Latents for Robotic World Models](<https://arxiv.org/abs/2610.22364>)**

作者 Chenyuan Zhou、Yining Hong、Huang Huang 等，研究团队涉及 Stanford、CMU 和 Toyota Research Institute。

这篇论文与前一篇具有相似思想，但研究对象从小型动作预测网络扩展到了大规模视频世界模型。

### 9.1 T2-z 的核心思想

设视频世界模型为：

$$
\hat Y=
F_\theta(I_t,A,z_e)
$$

其中：

- $I_t$：当前观测。
- $A$：待评估动作。
- $z_e\in\mathbb R^{32}$：当前环境隐变量。
- $\hat Y$：预测未来视频。

训练时，每个环境都拥有一个可学习的环境隐变量，但不提供真实的质量、摩擦或弹簧刚度标签。

### 9.2 原始 Figure 3：交替训练和测试时优化

## T2\-z 原始 Figure 3

App source (HTML and JavaScript)

![Original T2-z Figure 3 showing alternating world-model optimization and environment latent optimization, followed by test-time latent optimization on a frozen world model](<https://paper-assets.alphaxiv.org/paper-figures/01a14260-79af-7b5a-823e-3c96d1577733/01a14334-b3d8-735b-a646-7eb7c8eaa69d.png>)

作者原始 Figure 3，Zhou et al., arXiv:2610.22364。图片由论文公开图像资源提供。

T2-z 采用两个交替阶段：

**Stage I：** 固定环境隐变量，训练共享世界模型参数 $\theta$。

**Stage II：** 冻结共享世界模型，更新每个训练环境的 $z_e$。

测试时遇到新环境，初始化一个新的 $z_e$，收集少量交互轨迹，冻结世界模型，只优化这个低维环境表示。

可以形式化为：

$$
\boxed{
z_e^*
=
\arg\min_{z_e}
\mathcal L_{\mathrm{FM}}
(\theta^*,z_e;\mathcal D_{\mathrm{adapt}})
}
$$

这里 $\mathcal L_{\mathrm{FM}}$ 是 Flow Matching 训练目标，$\mathcal D_{\mathrm{adapt}}$ 包含测试环境中已经观察到的动作及真实后果。

优化完成后，再使用同一个 $z_e^*$ 预测不同候选动作：

$$
\boxed{
\hat Y^{(k)}
=
F_{\theta^*}(I_t,A^{(k)},z_e^*)
}
$$

### 9.3 为什么要交替优化？

如果世界模型权重与隐变量始终同时更新，网络可能将环境差异吸收到共享参数中，而让隐变量失去明确作用。

交替训练在优化上强制分工：共享网络负责学习跨环境的动态规律，隐变量负责解释环境之间的剩余差异。

但这只是一种训练归纳偏置，并不保证物理因素唯一可辨识，也不保证 latent 各维与真实质量、摩擦参数一一对应。

### 9.4 论文实验效果

T2-z 在七个仿真设置和四项真实机器人任务上进行了评估。按仿真和真机分别汇总：

T2-z · 候选动作选择成功率



| domain | 原始世界模型 | T2-z |
| --- | --- | --- |
| 7 类仿真任务 | 37.9% | 74.2% |
| 4 类真实任务 | 26.47% | 70.8% |



按论文仿真和真机主表分别汇总，不混合不同数据域。成功率来自候选动作选择协议。

此外，四项真机任务平均的物体状态预测误差由 19.30 像素降低至 10.85 像素。

作者使用的默认环境隐变量为 32 维，测试时进行 40 步隐变量优化；视任务不同，使用一条或两条交互轨迹进行适应。

需要注意，这里的“一条交互轨迹”包含一段观测与动作序列，并不一定是一次单步动作。

### 9.5 原始 Figure 4：学习到的 latent 是否具有物理结构？

## T2\-z 原始 Figure 4

App source (HTML and JavaScript)

![Original T2-z Figure 4 PCA visualization of learned environment latents under different friction, mass, scene background, and combined mass friction changes](<https://paper-assets.alphaxiv.org/paper-figures/01a14260-79af-7b5a-823e-3c96d1577733/01a14334-b2c9-73f4-b70c-efdafa29e91c.png>)

原图来源：Zhou et al., Figure 4。圆形表示训练环境，三角形表示测试环境；物理属性颜色和大小是作者事后标注用于分析，并非训练监督标签。

图中较明显的现象是：单一摩擦变化可形成相对连续的潜空间结构；当质量和摩擦同时变化时，二维 PCA 投影能够表现出两个因素相关的变化方向。

但 PCA 只是可视化。它不能证明模型恢复了真实的、唯一可解释的物理参数，更不能保证在训练范围外仍然具有相同结构。

### 9.6 T2-z 还有什么不足？

其大型视频世界模型基于 BWM / Wan2.2 视频骨干，虽然只优化 32 维隐变量，但仍然需要运行大模型的反向计算。

在作者报告的一张 H200 GPU 上，处理一条交互轨迹并生成五条候选预测视频的计算时间约为 18.09 秒。它快于论文中的部分测试时适应基线，但仍然不是可以直接放进 20–50 Hz 底层伺服循环的方案。

此外，论文的动作选择实验使用了包含至少一个满足目标条件动作的候选集合，因此证明的是**对给定候选集合进行更好的物理结果预测和选择**，尚未证明能够在开放连续动作空间内自主发现最优操作。

---

## 十、两篇论文的关键对比

| 维度 | Kajitsuka et al. | T2-z |
|--------|--------|--------|
| 在线调整什么 | 物体物理隐变量 | 环境隐变量 |
| 主干模型 | 小型多步动力学预测器 + DP | 大型视频世界模型 |
| 隐变量维度 | 实验主要为 1 维 | 32 维 |
| 学习数据 | 含自适应动作的示教 | 跨环境动作–视频轨迹 |
| 在线用途 | 直接条件化策略动作 | 预测候选动作后果 |
| 关键局限 | 新质心配置泛化有限 | 视频推理与优化成本较高 |

两者共同验证的是：不必每次都更新 VLA 或世界模型的大量参数，低维环境表示也可以承载有用的适应信息。

但其控制接口不同：第一篇将物理表征直接交给模仿策略，第二篇使用更新后的世界模型评估候选动作，因此不能直接比较两篇的成功率。

---

## 十一、科研延伸：物理隐变量如何成为长时序 Memory？

此前的 Memory 课程主要讨论历史状态、任务事件和动作信息。

今天的物理隐变量提供了另一种值得研究的记忆：

$$
\boxed{
M_t^{\mathrm{physics}}=\hat d_t
}
$$

例如机器人第一次抓取物体后发现其重心偏右，随后放下物体，准备重新抓取。

此时最新图像可能与第一次抓取前十分相似，但机器人已经获得了一条重要的物理知识：该物体的重量分布并不均匀。

如果只保留最近两帧 RGB 图像，这种知识可能消失。

而持续维护：

$$
\hat d_t
$$

就可以在下一次动作中利用更早交互的信息。

但物理记忆应与物体身份或场景关联：

$$
M_t=
\{(\mathrm{object\ id},\hat d,\mathrm{confidence})\}
$$

这是一种可研究的扩展设计，不是上述两篇论文已经完整实现的多物体长期记忆系统。

尤其要注意，当物体被更换或发生显著物理变化时，需要明确重置、重新辨识或更新隐变量。

## 十二、与 WAM、PGWM、QGF 如何结合？

对于冻结的 VLA / WAM，可以考虑一个研究型闭环：

$$
\boxed{
\hat d_t
=
\mathcal U(
\hat d_{t-1},
o_t,
a_{t-1},
o_{t-1}
)
}
$$

$$
A_t^{(k)}
\sim\pi_\theta(o_t,l,M_t)
$$

$$
\hat z_{t+H}^{(k)}
=
F_\psi(z_t,A_t^{(k)},\hat d_t)
$$

$$
A_t^*=
\arg\min_{A_t^{(k)}}
\hat J(A_t^{(k)};\hat d_t)
$$

如此，世界模型不仅根据当前图像预测动作后果，还能够根据已观察到的物理响应调整预测。

对于动作块验证，可以进一步区分两种误差来源：

- 当前隐变量估计错误，导致模型预测动力学不准确。
- 当前隐变量估计合理，但真实执行发生了新的扰动或接触模式切换。

两者的干预方式可能不同。前者应优先改进系统辨识，后者可能需要动作修正或任务级重规划。

然而，要实现这一系统仍需要解决一个根本问题：**仅凭有限的动作预测误差，怎样区分环境参数变化与世界模型本身的建模误差？**

不能在所有预测误差上都强行更新 $\hat d_t$，否则 latent 可能把模型错误也错误地吸收到所谓物理属性中。

## 十三、建议的科研实验设计

建议从单臂推动任务开始，再扩展到双臂协同搬运，构建固定初始位姿、可控质心偏移和可控摩擦的任务集合。

| 实验 | 方法 | 检验目标 |
|--------|--------|--------|
| A | 标准 DP / VLA | 无物理适应基线 |
| B | 增长观测历史窗口 | 更长历史能否替代显式辨识 |
| C | RLS 显式物理参数估计 | 解析参数模型的有效性 |
| D | 小型 Latent Dynamics + 在线优化 | 物理隐变量的独立收益 |
| E | D + 多物体物理 Memory | 长时序保留物理信息的收益 |
| F | D + 主动试探动作 | 信息丰富的探索是否改善辨识 |

需要把实验分成三类数据分布：已见物理参数组合、训练区间内未见组合，以及超出训练范围的 OOD 组合。

评估指标不仅包括任务成功率，还需要记录：

- 动力学一步与多步预测误差。
- 真实参数估计误差（仅当物理真值可获得时）。
- 隐变量收敛时间和估计方差。
- 错误估计导致的无谓重抓取次数。
- 交互数据和梯度更新预算。
- 端到端机器人控制延迟。
- 已见、未见物体的分别成功率及统计置信区间。

最值得做的一项消融是比较**相同历史数据量下，历史编码器和显式隐变量优化的效果**，而不是单纯比较短历史与长历史策略。

同时应严格分离训练、系统辨识和最终评估轨迹；不能在最终测试动作执行之后，用它的真实结果反向调整模型，再把这一动作的预测当作事前预测。

## 十四、常见误区

**误区一：物理隐变量就是质量、摩擦或质心的真实估计。** 不一定。隐变量可能编码多种相关因素，缺乏唯一物理解释。

**误区二：预测误差越大，更新隐变量越有利。** 不一定。误差可能来自遮挡、接触模式改变或世界模型失配，盲目更新可能让估计发散。

**误区三：历史越长，物理辨识越准确。** 历史是否提供信息取决于动作激励、观测质量与训练覆盖范围，而不是长度本身。

**误区四：只更新 32 维 latent，就一定能实时运行。** 若其梯度来自大型视频模型，计算成本仍可能很高。

**误区五：在线适应提高成功率，就等于具备 OOD 鲁棒性。** 训练范围附近的参数插值与真正训练外物理机制的泛化是两个不同问题。

## 十五、课后思考题

**题目 1（数学推导）**

假设机器人推动模型为：

$$
y_t=\theta u_t+\epsilon_t
$$

先验：

$$
\theta\sim\mathcal N(0.8,0.25)
$$

测量噪声：

$$
R=0.04
$$

机器人执行：

$$
u_t=0.4,\qquad y_t=0.24
$$

请计算贝叶斯更新增益、参数后验均值和后验方差，并解释如果 $u_t=0$，本次观测为什么几乎不能帮助辨识 $\theta$。

**题目 2（科研设计）**

你有一个冻结的 $\pi_{0.5}$ 策略和一个 JEPA 潜空间世界模型。现在真机要操作重心未知的盒子。

请设计一种只更新低维物理隐变量、不修改 VLA 主干参数的在线适应方法，明确如何收集初始接触数据、定义多步预测损失、设置置信度与更新限制，以及如何判断需要重新辨识还是直接重规划。

要求最终实验能够区分“辨识能力提高”和“多用了几次动作查询”带来的收益。

## 十六、参考文献

1. Ljung, L. *System Identification: Theory for the User*\. Prentice Hall, 1999. 经典系统辨识理论。
2. Kumar et al. *RMA: Rapid Motor Adaptation for Legged Robots*\. RSS, 2021. [论文链接](<https://arxiv.org/abs/2107.04034>)
3. Wang et al. *In-Context World Modeling for Robotic Control*\. 2026-06-24. [In-Context 世界模型与系统辨识](<https://arxiv.org/abs/2606.26025>)
4. Kajitsuka, Murooka &amp; Kanehiro. *Online Adaptation to Latent Physical Properties for Learning from Demonstration*\. 2026-11-04. [本讲主要论文及原始 PDF](<https://arxiv.org/abs/2611.06118>)
5. Zhou et al. *T2-z: Test-Time Optimization of Environment Latents for Robotic World Models*\. 2026-10-15. [本讲第二篇论文](<https://arxiv.org/abs/2610.22364>)
6. [T2-z 原始架构图与实验结果页面](<https://www.alphaxiv.org/abs/2610.22364>)

---

**一句话总结：** 在线系统辨识让机器人利用真实动作后果更新对隐藏动力学的认识；物理隐变量则将这种认识压缩成可供策略和世界模型使用的低维条件，使冻结模型也具有一定在线适应能力，但辨识效果仍受动作信息量、模型正确性和训练分布覆盖范围限制。
