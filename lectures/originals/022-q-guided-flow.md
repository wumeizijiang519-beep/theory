# 第022讲｜Q-Guided Flow：如何利用强化学习的价值梯度改进 VLA 动作生成？

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

2026 年 11 月 4 日

难度 ★★★★★  预计 18–22 分钟  前置：Diffusion/Flow Matching、Bellman、Actor-Critic、Action Chunking

上一讲研究了层级强化学习和过程奖励，解决了长时序任务中“应该奖励什么”的问题。今天进一步研究：**已经有了奖励函数和 Q 网络，如何真正改进一个通过 Flow Matching 生成动作的 VLA 策略？**

这个问题直接关系到 $\pi_{0.5}$、世界动作模型（WAM）以及 Q-guided Flow 类机器人后训练方法。

## 一、研究动机：为什么 VLA 不能直接照搬 PPO 或 TD3？

在经典连续控制中，确定性 Actor 的策略更新很直接：

$$
\max_\theta\mathbb E_s
\left[Q_\phi(s,\pi_\theta(s))\right]
$$

对参数求梯度：

$$
\nabla_\theta J
=
\mathbb E_s\left[
\nabla_aQ_\phi(s,a)\big|_{a=\pi_\theta(s)}
\nabla_\theta\pi_\theta(s)
\right]
$$

直观来说，Critic 告诉 Actor 动作应该向哪个方向变化，而 Actor 沿这个方向更新。

但 Flow-Matching VLA 的动作不是一次前向直接输出，而是从高斯噪声开始，经多次速度场积分获得：

$$
\epsilon\rightarrow x_{\tau_1}
\rightarrow x_{\tau_2}\rightarrow\cdots
\rightarrow A
$$

于是直接计算 $\nabla_\theta Q(s,A)$，意味着梯度需要穿过整个生成链。对于大规模 VLA，这种 Backpropagation Through Time（BPTT）不仅消耗显存，还可能出现梯度不稳定。常规策略梯度所需的归一化动作对数概率也不方便直接取得。

这引出本讲的核心思想：

**不要把 Q 梯度穿过整个 Flow 采样链，而是把它转换成局部的速度场改进监督。**

## 二、Flow Matching 的基础数学

### 2.1 动作块如何从噪声生成？

设当前机器人的条件为：

$$
c_t=(o_t,l,s_t)
$$

包括视觉观测 $o_t$、语言指令 $l$、本体状态 $s_t$。

VLA 生成长度为 $H$ 的动作块：

$$
A=[a_t,a_{t+1},\ldots,a_{t+H-1}]
\in\mathbb R^{H\times d_a}
$$

其中 $d_a$ 是单步动作维度。

对于标准线性条件 Flow Matching，定义：

$$
\boxed{
x_\tau=(1-\tau)\epsilon+\tau A
}
$$

$$
\epsilon\sim\mathcal N(0,I),\qquad \tau\in[0,1]
$$

注意，$\tau$ 是**生成过程中的人工时间变量**，不是机器人真实控制时间。

因此：

$$
\frac{dx_\tau}{d\tau}=A-\epsilon
$$

训练一个神经网络速度场：

$$
v_\theta(x_\tau,\tau,c_t)
$$

最小化：

$$
\boxed{
\mathcal L_{\mathrm{FM}}
=
\mathbb E_{\epsilon,A,\tau}
\left[
\left\|
v_\theta(x_\tau,\tau,c_t)
-(A-\epsilon)
\right\|_2^2
\right]
}
$$

推理时，从 $x_0\sim\mathcal N(0,I)$ 出发，求解常微分方程：

$$
\frac{dx_\tau}{d\tau}
=v_\theta(x_\tau,\tau,c_t)
$$

最终得到动作块 $x_1$。

这意味着 Flow Matching 可以学习多模态动作分布：面对同一物体，机器人可以从左侧或右侧接近，而不是简单输出多个示教动作的平均值。

### 2.2 为什么仅模仿示教还不够？

Flow Matching 的监督来自示教数据分布 $p_{\mathcal D}(A\mid c)$，学到的是：

$$
p_\theta(A\mid c)\approx p_{\mathcal D}(A\mid c)
$$

但示教本身可能包含不理想的轨迹，且真实执行存在接触误差、视觉扰动和环境变化。

模仿学习的目标是**复现行为分布**，而强化学习希望提高未来回报：

$$
Q^\pi(s,A)
=
\mathbb E_\pi\left[
\sum_{k=0}^\infty\gamma^k r_{t+k}
\mid s_t=s,A_t=A
\right]
$$

这里把 $A$ 作为高层动作块。其执行时长和后续策略必须在 Q 函数定义中明确，否则不同长度的 Action Chunk 不具备直接可比性。

## 三、从行为约束强化学习推导 Q 引导

一个重要问题是：如果直接最大化 $Q(s,A)$，策略可能生成训练数据中从未出现过的异常动作。

为了避免偏离原始策略过远，可以构造行为约束优化：

$$
\boxed{
\max_\pi\ 
\mathbb E_{A\sim\pi(\cdot\mid s)}Q(s,A)
-
\alpha D_{\mathrm{KL}}
\left(\pi(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)\right)
}
$$

其中 $\pi_{\mathrm{ref}}$ 是示教或预训练参考策略，$\alpha>0$ 控制行为保守程度。

对策略分布进行变分优化，并加入概率归一化约束，可以推导：

$$
\boxed{
\pi^*(A\mid s)
=
\frac{1}{Z(s)}
\pi_{\mathrm{ref}}(A\mid s)
\exp\left(\frac{Q(s,A)}{\alpha}\right)
}
$$

其中 $Z(s)$ 是归一化常数。

这个式子说明：**最优改进分布可以理解为原始动作分布受到 Q 值的指数倾斜。**

当 $Q(s,A)$ 较高时，这些动作的相对概率上升；当 Q 值较低时，相对概率下降。

如果分布足够光滑且密度非零，对动作取对数梯度：

$$
\boxed{
\nabla_A\log\pi^*(A\mid s)
=
\nabla_A\log\pi_{\mathrm{ref}}(A\mid s)
+\frac{1}{\alpha}\nabla_AQ(s,A)
}
$$

因此可把策略改进理解为两部分：

- 原始策略的动作分布约束；
- Critic 提供的价值梯度引导。

但这个公式描述的是目标分布，不等于已经得到了 Flow 网络的参数更新规则。如何把 $\nabla_AQ$ 变成 $v_\theta$ 的训练信号，才是研究难点。

## 四、核心推导：从 Q 梯度到 Flow 速度修正

### 4.1 将生成过程视为一个最优控制问题

给定一个参考 Flow 速度场 $v_{\mathrm{ref}}$，我们在它上面增加一个修正：

$$
\dot x_\tau
=
v_{\mathrm{ref}}(x_\tau,\tau)+\Delta v(x_\tau,\tau)
$$

希望生成的终点动作具有更高 Q 值，同时不允许修正无限增大。

于是可以定义：

$$
\boxed{
V(x,\tau)=
\sup_{\Delta v}
\left[
Q(s,x_1)
-
\frac{\rho}{2}
\int_\tau^1\|\Delta v(x_u,u)\|_2^2du
\right]
}
$$

其中 $s$ 在单次动作生成过程中保持固定，$\rho>0$ 为修正惩罚系数。

这里的 $V(x,\tau)$ 是 **Flow 生成时间中的价值函数**，并不是机器人环境 MDP 的状态价值函数。

按照 Hamilton–Jacobi–Bellman（HJB）方程：

$$
0=
\partial_\tau V
+
\nabla_xV^\top v_{\mathrm{ref}}
+
\max_{\Delta v}
\left[
\nabla_xV^\top\Delta v
-\frac{\rho}{2}\|\Delta v\|_2^2
\right]
$$

令最大化项对 $\Delta v$ 的导数等于零：

$$
\nabla_xV-\rho\Delta v=0
$$

得到：

$$
\boxed{
\Delta v^*(x,\tau)
=
\frac{1}{\rho}\nabla_xV(x,\tau)
}
$$

**这就是 Q 引导 Flow 的关键理论桥梁：最优速度修正由生成时间价值函数的空间梯度决定。**

问题在于，我们通常只有评估干净动作块的 Critic $Q(s,A)$，并不知道中间生成状态上的 $V(x,\tau)$。

### 4.2 为什么只在生成后期进行 Q 引导？

当 $\tau$ 接近 1 时，距离最终动作只有很短的生成时间。

在速度场局部光滑、导数有界等假设下，可以使用一次欧拉预测估计参考终点：

$$
\boxed{
\hat x_1^{\mathrm{ref}}
=
x_\tau+(1-\tau)v_{\mathrm{ref}}(x_\tau,\tau)
}
$$

论文给出近终点的一阶近似：

$$
\boxed{
\Delta v^*(x_\tau,\tau)
=
\frac{1}{\rho}
\nabla_AQ(s,\hat x_1^{\mathrm{ref}})
+
O(1-\tau)
}
$$

这里 $O(1-\tau)$ 是近终点近似误差项。

它告诉我们：**靠近最终动作时，可以用干净动作的 Q 梯度近似生成过程中所需的速度修正。**

但不能因此声称所有生成时刻都适用同样的近似；当 $\tau$ 很小时，中间变量可能仍像高斯噪声，Critic 的动作梯度没有可靠语义。

## 五、一个可计算的数值例子

假设动作空间只有一个维度，参考 Flow 当前预测得到动作：

$$
\hat a^{\mathrm{ref}}=0.2
$$

Critic 具有简化形式：

$$
Q(a)=1-(a-0.8)^2
$$

所以：

$$
\frac{dQ}{da}=-2(a-0.8)
$$

在 $a=0.2$ 处：

$$
\frac{dQ}{da}=1.2
$$

若采用归一化梯度上升，步长为 $\alpha=0.05$，则：

$$
a^Q=0.2+0.05\frac{1.2}{|1.2|}=0.25
$$

比较改进前后的价值：

$$
Q(0.2)=0.64,\qquad Q(0.25)=0.6975
$$

Critic 预测得到改善。

如果当前 Flow 时间为 $\tau=0.8$，剩余时间为：

$$
\Delta_\tau=1-0.8=0.2
$$

那么为了让终点变化 $0.05$，对应的局部速度修正为：

$$
\boxed{
\widehat{\Delta v}_{Q}
=
\frac{0.25-0.20}{0.20}
=0.25
}
$$

因此，我们不需要把梯度穿过完整生成链，而是让 Actor 当前的局部速度变化去拟合 $0.25$。

数值示例：从 Q 改进到速度修正

![原讲义教学示意图 1](../assets/022/diagram-1.svg)

教学自绘示意。动作值、Q 函数和梯度均为教学构造，并非论文实验数据。

这里还有一个很重要的工程细节：当 $\tau$ 极其接近 1 时，$(1-\tau)$ 很小，相同的动作位移会变成很大的速度目标。因此实际训练需要处理数值稳定性、归一化、梯度裁剪和修正步幅。

---

## 六、最新论文案例：Q-VGM

2026 年 6 月 6 日首发 · 2026 年 9 月 17 日更新 v5 · arXiv 预印本

**[Q-VGM: Q-Guided Value-Gradient Matching for Offline-to-Online RL of Flow-Matching VLA Policies](<https://arxiv.org/abs/2606.08015>)**

作者：Ziqian Wang、Rui Zhang、Yitian Liu、Xingjian Mao、Minqian Wang、Yao Mu。

本讲以论文 **v5（2026-09-17）** 为准。该论文早期版本的方法表述、作者列表及实验数字与最新版存在差异，不能把旧版的 LIBERO 75.0%→92.5% 和最新版本的 84.6%→90.7% 混用。

### 6.1 作者原始方法图

## Q\-VGM · 论文原始 Figure 1

App source (HTML and JavaScript)

![Q-VGM original Figure 1 showing critic-guided local velocity matching and frozen VLA critic architecture](<https://arxiv.org/html/2606.08015v5/figures/qvgm_overview_v2.png>)

原图来源：Wang et al., arXiv:2606.08015v5, Figure 1。[查看高清原图](<https://arxiv.org/html/2606.08015v5/figures/qvgm_overview_v2.png>)。

图中最重要的结构是右侧的三部分：冻结的 VLA Backbone 提取状态表征；Action-Sensitive Chunk Critic 评价动作块；Q 梯度构造局部速度修正目标，用于更新 Action Expert。

左侧则对比了直接穿越完整 Flow 链进行反向传播和局部速度匹配的区别。

### 6.2 算法：四个关键步骤

**第一步：构建动作敏感的 Critic。**

论文使用冻结 VLM 特征压缩得到 RL Token：

$$
z_{\mathrm{rl}}=E_{\mathrm{RL}}(o,l,s)
$$

然后训练：

$$
Q_\phi(z_{\mathrm{rl}},A)
$$

由于高维视觉语言特征容易让 Critic 对动作输入不够敏感，作者在 Critic 多层网络中反复注入动作块信息。

这旨在提高：

$$
\nabla_AQ_\phi(s,A)
$$

的可用性。不过，网络对动作敏感不意味着其梯度一定准确，尤其在训练分布之外。

**第二步：用参考 Flow 估计干净动作。**

对于生成后期 $K-M,\ldots,K-1$ 的状态：

$$
\hat x_1^{\mathrm{ref}}
=
x_{\tau_k}
+(1-\tau_k)v_{\mathrm{ref}}(x_{\tau_k},\tau_k)
$$

论文默认使用 $K=10$ 个生成步，选取后 $M=5$ 个生成步进行引导。

**第三步：利用 Q 梯度寻找改进动作。**

从 $\hat x_1^{\mathrm{ref}}$ 出发执行有限次归一化梯度上升：

$$
\boxed{
\hat x_1^{(j+1)}
=
\hat x_1^{(j)}
+
\alpha
\frac{\nabla_AQ(s,\hat x_1^{(j)})}
{\|\nabla_AQ(s,\hat x_1^{(j)})\|_2}
}
$$

论文使用最多 $J=3$ 步，并设置 Keep-Best 策略：如果新候选在 Critic 下没有取得严格改进，就停止并保留先前较优的动作。

**第四步：将改进动作转换为速度监督。**

令 $x_1^Q$ 是被接受的改进动作，构造：

$$
\boxed{
\widehat{\Delta v}_Q
=
\frac{x_1^Q-\hat x_1^{\mathrm{ref}}}
{1-\tau_k}
}
$$

然后最小化：

$$
\boxed{
\mathcal L_{\mathrm{align}}
=
\sum_{k=K-M}^{K-1}
\left\|
(v_\theta-v_{\mathrm{ref}})
-\operatorname{sg}(\widehat{\Delta v}_Q)
\right\|_2^2
}
$$

其中 $\operatorname{sg}$ 表示停止梯度。

训练时，生成状态和 Critic 构建的目标都不参与完整路径反向传播，仅局部 $v_\theta$ 接收梯度。

这使 Critic 的知识被逐渐吸收到 Flow 策略参数中。正式推理时可以不再运行 Critic，避免每次采样都额外进行 Q 梯度搜索。

## 七、Offline-to-Online RL：为什么先 IQL，再使用在线 TD？

Q-VGM 的另一个关键贡献是把训练组织为离线初始化和在线继续改进两个阶段。

### 7.1 离线阶段：避免过度高估数据外动作

假设数据集包含动作块转移：

$$
\mathcal D=\{(s,A,R_H,s',d)\}
$$

其中 $R_H$ 是动作块内的折扣累计奖励：

$$
R_H=\sum_{i=0}^{H-1}\gamma^i r_{t+i}
$$

如果直接从当前策略采样下一动作进行 TD 估计，可能查询没有被数据覆盖的高 Q 动作，产生过高估计。

因此论文离线 Critic 使用 Implicit Q-Learning（IQL）思路，学习 expectile 状态价值 $V_{\mathrm{IQL}}$，构造：

$$
\boxed{
y_{\mathrm{offline}}
=
R_H+
\gamma^H(1-d)V_{\mathrm{IQL}}(s')
}
$$

其重要特征是：离线 TD 目标不需要从当前 Actor 产生一个可能处于分布外的下一动作。

### 7.2 在线阶段：让 Critic 追踪不断改进的策略

随着机器人实际执行并产生新的交互数据，Critic 的目标改为：

$$
\boxed{
y_{\mathrm{online}}
=
R_H+
\gamma^H(1-d)
\min_i Q_{\bar\phi_i}(s',A')
}
$$

其中：

$$
A'\sim\pi_\theta(\cdot\mid s')
$$

这里的 $A'$ 是当前策略在下一状态生成的动作块，$\bar\phi_i$ 是目标 Critic 参数。

两阶段保留同一个 Actor 改进目标，但更换 Critic 的 Bootstrap 方式；同时通过 EMA 更新参考策略以缓解更新震荡。

这与上一讲 SMDP Bellman 方程存在直接联系：如果 Action Chunk 完整执行 $H$ 个物理步，那么未来价值应乘以 $\gamma^H$，而不是简单乘以 $\gamma$。如果执行前缀的长度动态变化，则应改用实际执行长度与相应累计奖励。

## 八、论文实验：Q-VGM 到底提升了多少？

### 8.1 LIBERO 四套件结果


| method | 平均成功率 |
| --- | --- |
| Few-shot SFT | 84.6% |
| Filtered BC 离线 | 85.1% |
| QFQL 推理引导 | 87.5% |
| Q-VGM 离线 | 90.7% |
| PPO 在线 | 97.4% |
| Q-VGM 在线 | 98.4% |

*LIBERO 四套件等权平均；离线与在线使用不同交互预算。来源：Q-VGM v5 Table II*



论文报告：在每套件额外收集 150 条策略 rollout 的条件下，离线 Q-VGM 从 84.6% 提高至 90.7%，提升 6.1 个百分点。

继续在线学习后，Q-VGM 达到 98.4% ± 0.2%，PPO 为 97.4% ± 0.3%。表中在线结果使用的训练数据预算不同于离线阶段，因此不能把离线和在线的柱形差异解释为纯算法贡献。

LIBERO · Q-VGM 在线平均成功率

# 98.4%

较 PPO +1.0 pp

达到 95% 带探索噪声成功率的样本效率

# 5.35×

PPO 平均所需回合数 / Q-VGM

这个 5.35 倍只针对论文定义的四套件训练回合预算阈值，不代表端到端训练墙时快 5.35 倍，也不代表 GPU FLOPs 更少。

### 8.2 双臂真机结果



*原对话图组待补。*



论文在三种双臂真机任务上测试：Handover Mic、Pick Cup、Lift Pot。

每项任务初始使用 10 条示教，再由策略收集 100 条 rollout 进行离线后训练；每个方法每项任务评估 20 次。

| 任务 | Few-shot SFT | Q-VGM |
|--------|--------|--------|
| Handover Mic | 12/20 | 19/20 |
| Pick Cup | 15/20 | 20/20 |
| Lift Pot | 13/20 | 20/20 |
| **合计** | **40/60** | **59/60** |

即从 66.7% 提升到 98.3%。不过，这些测试使用分布内初始配置，三项任务的样本量较小，尚不足以证明方法对新物体、不同相机布局或复杂扰动具有同等效果。

### 8.3 为什么消融很重要？

论文的在线 LIBERO-Spatial 消融得到：

| 组件修改 | 成功率 |
|--------|--------|
| 完整 Q-VGM | 99.8% |
| 所有 Flow 步都做局部匹配 | 96.2% |
| 移除 Keep-Best | 95.0% |
| 使用当前 Actor 构造参考目标 | 82.0% |

这些实验说明，**局部近终点近似、目标选择和参考策略稳定性都影响结果**。并不是简单加入一个 Q 网络就一定能提升 VLA。

## 九、与其他 Q-Guided Flow 方法有什么区别？

2026 年 9 月的另一篇论文 [VGFM: Expressive Robot Policies via Dense Value Guidance in Flow Matching](<https://arxiv.org/abs/2609.14261>)（Prajwal Koirala、Mark Campbell）提供了不同的实现思路。

VGFM 直接采用 x-prediction 参数化，让网络在每个 Flow 时刻输出对最终动作的预测 $\hat A_\theta$，因此可以把 Q 损失直接施加在中间生成步骤：

$$
\mathcal L_{\mathrm{VGFM}}
=
\alpha\mathcal L_{\mathrm{FM}}
-
\mathbb E[Q_\phi(s,\hat A_\theta)]
$$

这样也能避免完整 Flow 链 BPTT，但它和 Q-VGM 的具体训练目标不同。

| 方法 | Q 信号如何使用 | 是否更新 Actor | 推理是否额外调用 Critic |
|--------|--------|--------|--------|
| Best-of-N | 对多个完成动作重排序 | 否 | 是 |
| Test-Time Q Guidance | 生成过程中调整速度场 | 否 | 是 |
| VGFM | 在中间时刻的动作预测上优化 Q | 是 | 通常否 |
| Q-VGM | Q 梯度构造局部速度监督 | 是 | 否 |

VGFM 在 OGBench 的 Cube Single 任务上报告 $99\pm1$ 的归一化得分，但在 Cube Double 和部分长时序导航任务上并非最优。Q-VGM 则以 $\pi_{0.5}$ VLA 的 LIBERO 与双臂真机后训练为重点。两者的模型、基准和训练预算不同，不能直接拿表中的成功率判断哪种指导方法普遍更优。

## 十、工程实现与科研实验建议

对于已有模仿学习 checkpoint 的 VLA 或 WAM 项目，最值得关注的不是直接复现高成功率，而是验证以下机制是否成立。

### 10.1 Critic 梯度是否真的可信？

随机选择一个机器人状态 $s$ 和参考动作块 $A$，计算：

$$
g=\nabla_AQ_\phi(s,A)
$$

然后沿梯度方向取不同小步长 $\eta$：

$$
A_\eta=A+\eta\frac{g}{\|g\|_2+\epsilon}
$$

一方面测量：

$$
\Delta Q_{\mathrm{pred}}
=
Q_\phi(s,A_\eta)-Q_\phi(s,A)
$$

另一方面将这些候选动作实际执行或放入可用的高保真仿真环境，测量真实回报变化。

如果 Q 值持续上升，但真实成功率下降，说明可能出现 Critic Exploitation：策略利用了 Critic 的误差，而不是找到了真正更好的动作。

### 10.2 Q 引导是否破坏动作的物理可行性？

动作向量可能包含关节角、末端位姿、旋转表示和夹爪开合。

直接对归一化动作做欧氏梯度更新，不保证其仍满足：

$$
q_{\min}\leq q\leq q_{\max}
$$

$$
|\dot q|\leq \dot q_{\max}
$$

以及碰撞距离、接触力和其他动力学约束。

因此在真机上，应增加运动学与动力学安全校验，并针对动作不同维度进行合理尺度处理。Q 引导不是安全控制屏障的替代品。

### 10.3 如何设计公平对照？

建议以相同的 VLA checkpoint、相同 rollout buffer、相同 Critic 网络和相同动作归一化统计为前提，比较四类方案：仅 SFT、Best-of-N、推理期 Q Guidance、训练期 Q-VGM/VGFM。

分别记录任务成功率、平均回报、Critic 梯度与真实回报一致性、模型显存、每次策略推理延迟及训练 GPU 时间。

尤其要区分两种预算：

**交互预算**：实际机器人执行多少条 episode、多少控制步。

**计算预算**：Actor/Critic 更新次数、Q 梯度查询次数、Flow 采样次数以及 GPU 时间。

一个方法可以更节省真机数据，却消耗更多离线计算，不能只用一个数字概括“效率更高”。

## 十一、与长时序记忆、WAM 和动作块验证的结合

今天的内容与此前三讲可组成一个更完整的研究框架：

历史记忆、世界预测与 Q 引导的联合研究框架

**Memory / 当前视觉 / 语言指令**

获得任务历史与当前状态上下文

**Flow Actor**

生成候选动作块

**World Model + Critic**

预测未来并评价动作价值

**Q-Guided Velocity Matching**

将价值梯度转化为 Actor 的局部更新

**执行、验证、反馈与重新规划**

更新数据、状态与任务记忆

本讲提出的研究组合示意，不是 Q-VGM、VGFM 或 动作块一致性验证 论文已共同实现的系统。

这里存在两个不同但互补的价值信号。

世界模型的状态预测：

$$
\hat z_{t+k}=F_\psi(z_t,A_{t:t+k-1})
$$

帮助判断未来可能发生什么。

Critic：

$$
Q_\phi(z_t,A_t)
$$

则估计采取该动作块后能够获得多大的长期回报。

预测准确不等于回报高；Q 值高也不代表预测动力学可靠。

一个具有研究价值的方向，是在 Q 引导中引入世界模型的不确定性或动作验证信息，在数据支持不足时降低梯度引导强度。但这需要实际训练与消融验证，不能直接声称会优于原 Q-VGM。

## 十二、常见误区与理论边界

**误区一：Q 值变高，说明真实任务一定更成功。** Critic 只是价值估计器，尤其在 OOD 动作附近可能严重失准。Keep-Best 只能检查预测 Q 是否改进，不能保证实际回报改进。

**误区二：Q-VGM 完全不需要采样链。** 它避免了完整生成链的梯度反向传播，但仍需要前向生成中间状态，不能认为训练计算量与 Flow 步数无关。

**误区三：越靠近最终动作，Q 引导越强越好。** 近终点近似更可信，但 $(1-\tau)^{-1}$ 会放大速度目标，需要额外控制数值尺度和更新幅度。

**误区四：离线成功就代表能直接迁移真机。** 离线 Critic 依赖数据支持范围。不同机器人动力学、夹爪、相机与任务语义都可能导致价值梯度失效。

**误区五：Q-Guided Flow 与标准策略梯度完全等价。** 局部速度匹配基于特定最优控制视角和近终点近似；它不是对任意 Flow 策略的原始期望回报进行无偏梯度估计。

## 十三、课后思考题

**题目 1（数学推导）**

假设 $Q(a)=-(a-1)^2$，当前参考动作 $a_{\mathrm{ref}}=0.4$，Flow 时间为 $\tau=0.9$，归一化 Q 梯度上升步长 $\alpha=0.03$。

计算一次引导后的动作、Q 值变化，以及所需的局部速度修正。若将 $\tau$ 改为 0.99，为什么速度目标会明显增大？

**题目 2（科研实验）**

如果在双臂操作任务中，训练后 Critic 值明显上升，实际成功率却降低，你应该如何区分以下三种原因：Critic 过高估计、动作块物理约束被破坏、以及 Flow 速度匹配引入训练不稳定？

请设计三个独立消融，并说明每个实验需要固定哪些条件。

## 十四、参考文献

1. Lipman et al. *Flow Matching for Generative Modeling*\. ICLR 2023. [arXiv](<https://arxiv.org/abs/2210.02747>)
2. Kostrikov et al. *Offline Reinforcement Learning with Implicit Q-Learning*\. ICLR 2022. [arXiv](<https://arxiv.org/abs/2110.06169>)
3. Wang et al. *Q-VGM: Q-Guided Value-Gradient Matching for Offline-to-Online RL of Flow-Matching VLA Policies*\. arXiv v5，2026-09-17. [完整论文与原图](<https://arxiv.org/html/2606.08015v5>)
4. Koirala &amp; Campbell. *VGFM: Expressive Robot Policies via Dense Value Guidance in Flow Matching*\. 2026-09-13. [论文链接](<https://arxiv.org/abs/2609.14261>)
5. Zuo et al. *Δ Flow Matching for Robot Foundation Models*\. 2026-10-11. [延伸阅读：WAM/VLA 的高效单步 Flow 生成](<https://arxiv.org/abs/2610.15794>)

---

**一句话总结：** Q-Guided Flow 的核心是将强化学习 Critic 提供的动作价值梯度，转换为 Flow Matching 网络可学习的局部生成方向；真正决定方法能否可靠工作的，不只是 Q 值高低，还包括 Critic 梯度准确性、动作分布约束和生成过程的数值稳定性。
