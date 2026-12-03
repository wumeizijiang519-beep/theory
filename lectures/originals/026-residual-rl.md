# 第026讲｜残差强化学习与潜空间 Sim-to-Real：如何让冻结的 VLA 学会精细纠偏？

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

2026 年 11 月 8 日

难度 ★★★★★  学习约 18–22 分钟  前置：Actor-Critic、TD3、VLA、Sim-to-Real、表征学习

上一讲介绍了触觉接触动力学与 Sim-to-Real，重点是让机器人获得更可靠的物理反馈。但即使拥有正确的反馈，预训练 VLA 也不一定能精确完成接触操作。

例如，VLA 已经正确理解“按下红色按钮”，也生成了靠近红色按钮的动作，但末端位置偏离目标 3 mm，导致接触失败。

重新训练整个 VLA 不仅昂贵，还可能损害它已有的语言理解和跨任务泛化能力。

今天研究一个重要替代方案：

**冻结预训练 VLA，只训练一个小型强化学习策略，对其动作进行局部修正。再通过潜空间分布对齐，把仿真中学到的纠偏策略迁移到真实机器人。**

本讲将从 Residual Policy Learning 的数学原理出发，推导 TD3 残差策略优化、潜空间最优传输和非对称 Actor-Critic，并结合 2026 年 9 月的真实论文 VLaRL 进行分析。

## 一、研究动机：任务理解正确，为什么执行仍会失败？

VLA 通常负责从图像、语言和机器人状态生成动作：

$$
a_t^{\mathrm{VLA}}
=\pi_{\mathrm{base}}(o_t,l,s_t)
$$

其中 $o_t$ 是视觉观测，$l$ 是任务指令，$s_t$ 是本体状态。

这个策略可能已经掌握目标选择、操作顺序和基本运动技能，却依然受到几类误差影响：

| 误差来源 | 具体表现 | 可能的修正 |
|--------|--------|--------|
| 视觉定位偏差 | 末端偏离按钮中心 | 微小平移 |
| 动作执行偏差 | 机械臂没有完全跟踪命令 | 反馈修正 |
| 接触动力学差异 | 推动时物体发生偏转 | 调整方向或速度 |
| 物体几何变化 | 杯口与预测位置不一致 | 局部姿态调整 |

这类误差往往具有一个共同特点：**原始策略的任务方向基本正确，但末端动作不够精确。**

因此，不必总是重新学习从观察到动作的整个映射，而可以把原始策略作为名义控制器（Nominal Controller），让强化学习只负责改进局部动作。

## 二、核心理论：Residual Policy Learning

### 2.1 残差策略的定义

设原始控制策略输出：

$$
a_t^0=\pi_0(o_t,l,s_t)
$$

再训练一个残差策略：

$$
\delta a_t=\pi_\psi^{\mathrm{res}}(h_t)
$$

其中 $h_t$ 可以包含当前观测、名义动作、历史状态、力传感器反馈及其他部署时可获得的信息。

最终执行：

$$
\boxed{
a_t=a_t^0+\alpha\,\delta a_t
}
$$

$\alpha$ 是残差缩放因子，用来限制纠偏动作的幅度。

名义控制与残差纠偏的分工

![原讲义教学示意图 1](../assets/026/diagram-1.svg)

教学自绘：残差控制的基本思想。并非 VLaRL 原论文图。

### 2.2 为什么残差学习可以简化强化学习问题？

假设原始策略已经使机械臂到达目标附近。剩余的控制问题集中在一个比较小的动作邻域：

$$
a_t\in
\left\{
a_t^0+\alpha u:
u\in\mathcal U_{\mathrm{res}}
\right\}
$$

当原始策略足够好、纠偏动作确实较小时，残差学习通常比完全从随机动作开始更容易探索到有效行为。

但这里不存在对任意任务都成立的样本效率保证。

如果名义策略根本没有到达正确物体附近，或者任务需要完全改变操作顺序，小范围残差就可能无能为力。

### 2.3 从原始 MDP 构造残差 MDP

设原始环境为：

$$
\mathcal M=(\mathcal S,\mathcal A,P,r,\gamma)
$$

原始策略为确定性的 $\pi_0(s)$，残差动作记为 $u$。

残差策略面对的有效转移分布可以定义为：

$$
\boxed{
P_{\mathrm{res}}(s'\mid s,u)
=
P(s'\mid s,\pi_0(s)+\alpha u)
}
$$

相应奖励为：

$$
r_{\mathrm{res}}(s,u)
=
r(s,\pi_0(s)+\alpha u)
$$

因此，残差策略仍然可以通过标准强化学习优化。

如果原始 VLA 是随机生成策略，并且当前采样名义动作会影响残差控制，那么残差策略的决策状态还需要包含该名义动作或其他足够历史信息，否则上述简化的马尔可夫条件可能不成立。

## 三、从确定性策略梯度推导残差 RL 更新

设残差 Actor 为：

$$
u_\psi(s)=\pi_\psi^{\mathrm{res}}(s)
$$

最终动作：

$$
a_\psi(s)=\pi_0(s)+\alpha u_\psi(s)
$$

定义环境 Critic：

$$
Q^\pi(s,a)
$$

在确定性策略梯度定理的通常假设下，忽略状态分布权重的标准写法为：

$$
\nabla_\psi J
=
\mathbb E_s
\left[
\nabla_\psi a_\psi(s)
\nabla_aQ^\pi(s,a)
\big|_{a=a_\psi(s)}
\right]
$$

由于 $\pi_0$ 冻结：

$$
\nabla_\psi a_\psi(s)
=
\alpha\nabla_\psi u_\psi(s)
$$

因此：

$$
\boxed{
\nabla_\psi J
=
\mathbb E_s
\left[
\alpha
\nabla_\psi u_\psi(s)
\nabla_aQ^\pi(s,a)
\big|_{a=\pi_0(s)+\alpha u_\psi(s)}
\right]
}
$$

这有两个重要结论。

第一，强化学习梯度只需要更新小型残差 Actor，不必反向传播至整个 VLA Backbone。

第二，$\alpha$ 也会缩放策略梯度。残差尺度非常小时，实际执行扰动小，但有效探索范围和学习信号也可能受限。

这与第 022 讲的 Q-Guided Flow 不同：Q-VGM 将 Critic 信息吸收到 Flow Actor 参数中；残差强化学习则保留原始 Actor，额外运行一个纠偏策略。

## 四、数值例子：残差规模到底有多大？

假设末端动作在网络内部被归一化到 $[-1,1]$，并假设某个平移维度中，归一化值 1 对应 40 mm 的物理位移。

原始 VLA 输出：

$$
a^0=0.20
$$

残差 Actor 输出：

$$
u=0.35
$$

取：

$$
\alpha=0.10
$$

则最终归一化动作为：

$$
a=0.20+0.10\times0.35=0.235
$$

物理位移由：

$$
0.20\times40=8.0\ \mathrm{mm}
$$

改为：

$$
0.235\times40=9.4\ \mathrm{mm}
$$

即末端位移增加 1.4 mm。

残差缩放因子的作用

名义位移

# 8.0 mm

残差修正

# \+1.4 mm

最终位移

# 9.4 mm

教学构造的动作尺度示例。物理单位换算必须取自实际机器人动作归一化配置。

这里不能误以为 $\alpha=0.1$ 就天然保证安全。残差仍可能令动作触碰障碍物、违反关节限制，或者在多个连续控制周期中累积为较大的位置偏差。

实际执行时还应包含控制限幅、运动学约束、接触力检测与异常停止机制。

---

## 五、核心问题：为什么仿真训练的残差策略可能无法直接上真机？

假设机器人已经在 MuJoCo 中训练好残差 Actor：

$$
u_t=\pi_\psi(z_t,a_t^0,s_t,f_t)
$$

这里 $z_t$ 是 VLA 内部视觉语言特征。

在仿真与真实场景中，即使物体几何状态相似，渲染图像与真实相机图像也有差异：

$$
o_t^{\mathrm{sim}}\neq o_t^{\mathrm{real}}
$$

经过 VLM 编码后：

$$
z_t^{\mathrm{sim}}
=
E_{\mathrm{VLM}}(o_t^{\mathrm{sim}},l)
$$

$$
z_t^{\mathrm{real}}
=
E_{\mathrm{VLM}}(o_t^{\mathrm{real}},l)
$$

预训练 VLM 虽然具备一定视觉泛化能力，却不保证：

$$
p(z^{\mathrm{sim}})=p(z^{\mathrm{real}})
$$

因此，残差 Actor 在仿真中学到的控制规则可能在真机潜变量上失效。

与直接做像素级 Sim-to-Real 不同，我们可以尝试**对齐已经由 VLA 提取的视觉语言潜变量**。

## 六、最优传输：如何对齐仿真和真实的潜变量？

### 6.1 为什么不直接使用逐帧 MSE？

假设有两段对应任务轨迹：

$$
Z_1^s,\ldots,Z_N^s
$$

$$
Z_1^r,\ldots,Z_M^r
$$

其中 $s$ 为仿真域，$r$ 为真实域。

两段轨迹可能完成同一个操作，但速度、暂停时间和接触发生时刻不同。

因此：

$$
\|Z_i^s-Z_i^r\|^2
$$

未必是合理的配对误差。

即使真实和仿真都在进行“推动积木”，第 20 帧也不一定表示同一个任务阶段。

### 6.2 Optimal Transport 的基本目标

构造一个 Mapper：

$$
\boxed{
\widetilde Z_i^s=M_\theta(Z_i^s)
}
$$

希望经过 Mapper 后，模拟潜变量分布尽可能接近真实潜变量分布。

定义样本之间的传输代价：

$$
\boxed{
C_{ij}=
\frac{\|M_\theta(Z_i^s)-Z_j^r\|_F^2}{SD}
+
\lambda_\tau(\tau_i^s-\tau_j^r)^2
}
$$

其中 $S$ 为 token 数量，$D$ 为 token 维度，$\tau\in[0,1]$ 是归一化任务进度。

第一项衡量潜空间差异；第二项鼓励把任务进度相近的仿真与真实观测进行匹配。

然后求解熵正则化最优传输：

$$
\boxed{
P^*=
\arg\min_{P\in\Pi(\mu,\nu)}
\left[
\sum_{ij}P_{ij}C_{ij}
+
\varepsilon\sum_{ij}P_{ij}(\log P_{ij}-1)
\right]
}
$$

$\Pi(\mu,\nu)$ 是具有指定行列边缘分布的非负传输矩阵集合，$\varepsilon>0$ 控制熵正则强度。

### 6.3 Sinkhorn 算法如何实现？

给定代价矩阵 $C$，构建：

$$
K_{ij}=\exp(-C_{ij}/\varepsilon)
$$

可以将正则化传输矩阵表示为：

$$
P=\operatorname{diag}(u)K\operatorname{diag}(v)
$$

通过交替更新：

$$
u\leftarrow \mu/(Kv)
$$

$$
v\leftarrow \nu/(K^\top u)
$$

使传输矩阵逐渐满足行和列的概率约束。

这里除法是逐元素操作。实际实现中常采用 Log-domain Sinkhorn，以减轻小 $\varepsilon$ 下的数值下溢。

### 6.4 最重要的理论边界

潜空间分布匹配不等于控制语义匹配。

例如，两个域中“向左推”和“向右推”的总体潜变量分布可能很相似；如果 Mapper 错误交换了这两个动作类别，即使统计距离较小，残差控制依然会失败。

因此，仅仅缩小：

$$
D(p_{\mathrm{sim}},p_{\mathrm{real}})
$$

不足以保证：

$$
\pi_{\mathrm{res}}(z_{\mathrm{sim}})
\approx
\pi_{\mathrm{res}}(z_{\mathrm{real}})
$$

还需要保留目标身份、任务阶段、动作条件等决策相关信息。

这正是为什么 VLaRL 在传输代价中引入任务进度项，但这种做法只能部分缓解错误配对，不能提供严格的语义一致性保证。

---

## 七、最新论文案例：VLaRL

2026 年 9 月 25 日 · arXiv v1 · 2026 年 11 月 8 日核实

**[VLaRL: Augmenting Vision-Language-Action Models with Simulation-Trained Latent-Conditioned Residual RL](<https://arxiv.org/abs/2609.30868>)**

作者：Namiko Saito、Kinam Kim、Heecheol Kim、Katsushi Ikeuchi、Yasuyuki Matsushita，主要来自 Microsoft Research Asia，并与 KAIST、东京大学有关联。论文目前是 arXiv 预印本。

### 7.1 原论文 Figure 2：完整训练和部署架构

## VLaRL · 作者原始 Figure 2

App source (HTML and JavaScript)

![VLaRL original Figure 2: fine-tuning the VLA, mapping simulated to real VLM latents, residual RL training in simulation and deployment on real hardware](<https://arxiv.org/html/2609.30868v1/pipeline.png>)

图片来源：Saito et al., arXiv:2609.30868v1, Figure 2。[打开论文原始高清图](<https://arxiv.org/html/2609.30868v1/pipeline.png>)。

这张图的核心是训练与部署之间的一个不对称设计。

**训练时：** 真实示教微调 VLA，再用仿真与真实视觉特征训练 Mapper，随后在仿真中使用 Mapper 后的特征训练残差策略。

**部署时：** 真实相机图像经过冻结 VLA 产生真实潜变量，直接送入残差策略。Mapper 不参与真机推理。

这相当于让仿真训练的输入去适应真实输入分布，而不是在真机部署时不断把真实潜变量转换回仿真域。

### 7.2 VLaRL 的四阶段实现

第一阶段，采集真实示教并微调 VLA。论文每项任务采集 32 条真实示教，使用 Franka Research 3 机械臂和 MuJoCo 数字孪生环境。微调后冻结 VLA。

第二阶段，训练潜变量 Mapper。论文使用 4 层 Transformer、16 个 Attention Heads，结合 Sinkhorn 分布匹配和时间进度约束学习仿真到真实的潜空间变换。

第三阶段，在仿真中训练残差 TD3。残差 Actor 使用 VLM 特征、名义动作、本体状态和腕部三维力反馈。Critic 可以在训练时访问仿真特权状态，但 Actor 只能使用真实部署可获得的观测。

第四阶段，冻结全部网络部署真机。训练好的残差网络直接利用真实潜变量修正 VLA 的名义动作，不进行在线 RL。

论文主要配置为：

| 参数 | 论文设置 |
|--------|--------|
| 残差 RL 算法 | TD3 |
| 残差动作维度 | 7 |
| 残差系数 $\alpha$ | 0.10 |
| 残差训练步数 | 60,000 environment steps |
| TD3 Batch Size | 256 |
| 折扣因子 | 0.99 |
| 真机每配置评测 | 40 次 |

以上参数均来自论文实验设置，而不是通用最优超参数。

## 八、为什么使用非对称 Actor-Critic？

在仿真里，Critic 可以使用物体精确位姿、目标状态、接触信息等特权变量：

$$
Q_\phi(s_t^{\mathrm{priv}},a_t)
$$

但 Actor 的输入必须受限于实际可部署的观测：

$$
u_t=\pi_\psi(z_t,a_t^0,s_t,f_t)
$$

这称为 Asymmetric Actor-Critic。

其思想是：**训练时允许评价器知道更多，部署时不让控制器依赖无法获得的信息。**

VLaRL 使用 TD3，通过双 Critic 缓解价值高估。例如一阶 TD 目标可以写成：

$$
\boxed{
y_t=r_t+\gamma(1-d_t)
\min_{i=1,2}Q_{\bar\phi_i}(s_{t+1},a_{t+1}')
}
$$

其中 $a_{t+1}'$ 是下一状态的名义动作加残差动作，在 TD3 中还可加入经裁剪的目标策略平滑噪声；$d_t$ 表示真正的终止标记。

此外，论文还从示教动作构造残差监督：

$$
\boxed{
u_t^{\mathrm{demo}}
=
\frac{
a_t^{\mathrm{demo}}-a_t^{\mathrm{VLA}}
}{\alpha}
}
$$

这个辅助目标使残差网络在训练早期有机会学习示教与名义动作之间的差异，而不是完全依赖稀疏奖励探索。

不过，如果示教动作已经与名义动作十分接近，辅助目标可能有利于稳定训练；如果示教动作存在明显偏差，辅助模仿项也可能限制强化学习发现更好的控制动作。

---

## 九、论文实验：真实机器人上究竟提升多少？

### 9.1 四类任务、两种 VLA Backbone

论文使用 Flower 和 GR00T N1.7 两种架构，在按钮按压、积木推动、杯子堆叠、抽屉关闭四种任务上进行对照。

## VLaRL · 作者原始 Figure 5

App source (HTML and JavaScript)

![VLaRL original Figure 5 showing frozen VLA and VLaRL real-robot success across four tasks and two backbones](<https://paper-assets.alphaxiv.org/paper-figures/01a0e59f-d1fd-7d57-8a82-5472a97a2189/01a1015d-f2ff-72f5-9318-f9db79dba532.png>)

作者原始 Figure 5：灰色为冻结 VLA 基线，蓝色为加入残差 RL 后的结果。[查看原论文图表与评测协议](<https://arxiv.org/html/2609.30868v1>)。

| 真机任务 | Backbone | 原 VLA | VLaRL |
|--------|--------|--------|--------|
| 按按钮 | Flower | 67.5% | 100.0% |
| 按按钮 | GR00T N1.7 | 87.5% | 95.0% |
| 推积木 | Flower | 22.5% | 50.0% |
| 推积木 | GR00T N1.7 | 45.0% | 52.5% |
| 堆杯子 | Flower | 65.0% | 70.0% |
| 堆杯子 | GR00T N1.7 | 17.5% | 45.0% |
| 关抽屉 | Flower | 65.0% | 87.5% |
| 关抽屉 | GR00T N1.7 | 45.0% | 55.0% |

每个任务–Backbone–方法配置进行 40 次真机评测。论文报告的八组成功率均有所提高。

Flower · 按按钮

# \+32.5 pp

27/40 → 40/40

GR00T · 堆杯子

# \+27.5 pp

7/40 → 18/40

这两组是相对明显的改善。相比之下，Flower 堆杯子的成功率仅从 26/40 增至 28/40，不能仅据此宣称存在稳定的统计显著提升。

**科研评价必须区分“观察到成功率更高”和“有充分统计证据证明方法更好”。** 论文并未为每个真机任务的提升提供完整的显著性检验；40 次试验对于小幅差异的统计分辨力仍有限。

### 9.2 消融一：移除 Mapper 会发生什么？

在 Flower Backbone 上，作者移除潜变量 Mapper，让残差策略直接用未对齐的仿真潜变量训练。

| 任务 | 完整 VLaRL | 去除 Mapper |
|--------|--------|--------|
| 推积木 | 50.0% | 0% |
| 堆杯子 | 70.0% | 0% |

两种任务的无 Mapper 配置均在 40 次真机测试中全部失败。

这是论文中最有力的消融证据之一。它说明在当前实验设置下，**残差策略即使在仿真中训练成功，也可能由于潜空间输入偏移而无法直接迁移**。

### 9.3 消融二：VLM Latent 真的提供额外信息吗？

移除 VLM Latent 后，残差网络仍保留名义 VLA 动作、本体状态和力反馈。

但按按钮成功率由 100% 降为 70%，推积木由 50% 降为 20%。

这说明在作者实验中，VLM 潜变量提供了名义动作和物理状态之外的有效上下文。

同时，作者采用 Integrated Gradients 分析残差动作对不同输入的敏感程度。VLM Latent 在各项任务中获得最大归因权重，但需要注意，**特征归因不等同于独立因果贡献**；去除特征的消融结果才提供更直接的功能证据。

### 9.4 未见过物体上的泛化

论文进一步使用训练残差策略时未见过的杯子、三角形与星形积木。



| task | 冻结 VLA | VLaRL |
| --- | --- | --- |
| 新形状积木推动 | 40% | 57.5% |
| 新杯子堆叠 | 55% | 62.5% |



来源：VLaRL 未见物体测试，分别为 16/40→23/40 和 22/40→25/40。测试对象范围有限，不等于开放世界泛化。

## 十、这篇论文还有哪些不足？

第一，**潜空间对齐没有解决接触动力学差异**。即使模拟和真实 VLM 特征相近，真实摩擦、材料顺应性和接触刚度仍可能不同。论文也承认 Mapper 主要处理视觉表征差异，而非全部物理 Reality Gap。

第二，**真实数据并非完全不需要**。VLaRL 不需要真机在线 RL，但依然使用每任务 32 条真实示教来微调 VLA、重建数字孪生并训练潜变量映射。因此它不是纯粹的零真实数据训练方法。

第三，**残差策略并非跨任务完全共享**。论文针对任务类别分别训练残差策略，且 Mapper 与 VLA Backbone 相关。两种 Backbone 的成功实验支持方法的架构适用性，却不意味着一个残差网络能够直接控制任意 VLA。

第四，**小残差不意味着可验证安全性**。残差输出可能累积产生不利轨迹。论文的成功率提升不能替代碰撞、力限制、延迟和异常恢复等工程安全评估。

## 十一、与 Q-Guided Flow、TactileLab 有何区别？

| 研究方法 | 改进对象 | 关键思路 | 部署时额外模块 |
|--------|--------|--------|--------|
| Q-VGM（第 022 讲） | Flow Action Expert | 用 Q 梯度训练原 Actor | 不必保留 Critic |
| TactileLab（第 025 讲） | 触觉观测与策略 | 仿真触觉表示、Teacher–Student | 触觉编码器与策略 |
| VLaRL（本讲） | 冻结 VLA 的输出 | 小型残差 RL + Latent Mapping | 残差 Actor |

其中 VLaRL 的主要优势是：保留原来的通用 VLA，同时通过局部策略增强接触执行精度。

缺点是增加了一个额外控制模块，并使最终执行动作依赖两个网络之间的时序和动作接口一致性。

## 十二、对 WAM、Q 引导流策略 和长时序机器人研究的启示

针对已有 WAM 或 VLA 系统，一个值得研究的组合是：

$$
a_t^{\mathrm{base}}
=
\pi_{\mathrm{VLA}}(o_t,l,M_t)
$$

$$
\delta a_t=
\pi_{\mathrm{res}}
\left(
z_t,a_t^{\mathrm{base}},s_t,f_t
\right)
$$

$$
a_t=a_t^{\mathrm{base}}+\alpha\delta a_t
$$

这里 $M_t$ 是第 020 讲介绍的历史记忆，$z_t$ 是当前 VLM 潜变量。

如果存在世界模型，还可以辅助预测残差执行后的状态：

$$
\hat s_{t+1}
=
F_\omega(s_t,a_t)
$$

但需要区分两种机制：

- **残差 RL** 试图提高当前动作的长期回报。
- **World Model Verifier** 试图判断预测的动作后果是否与实际观测一致。

两者的目标并不相同。可以研究世界模型异常信号是否应该抑制残差动作、触发重规划，或改变残差幅度；但这些都是尚未经过本论文验证的组合设计。

对于 Q-Guided Flow，值得研究的是：当 VLA Backbone 冻结时，训练一个轻量残差 Actor 是否比直接修改完整 Flow Action Expert 更节省计算，同时保留更多预训练泛化能力？

对比必须固定真实交互预算、仿真训练步数、原始 VLA checkpoint、控制频率和物理动作范围，才能分辨性能收益来自哪里。

## 十三、科研实验：如何验证残差策略真的学会了纠偏？

建议建立一个精密按钮按压或接触推动任务，配置四种对照：

| 方法 | 目的 |
|--------|--------|
| 原始 VLA | 基线 |
| VLA + 零初始化 Residual | 检查附加网络与动作接口影响 |
| VLA + Residual RL（无潜空间对齐） | 测量 Sim-to-Real 表征差异 |
| VLA + Residual RL（有潜空间对齐） | 测量完整方法收益 |

再加入 Residual Scale 消融，例如 $\alpha=0.02,0.05,0.10,0.20$，评估残差幅度与成功率、接触力和风险之间的关系。

应分别统计仿真成功率与真机成功率，不能只选取仿真中最好的配置直接宣称迁移有效。

还要额外记录残差修正是否改变目标语义。例如语言要求推红色积木时，残差策略不应把执行轨迹修正到蓝色积木。

特别重要的是 **残差责任归因实验**：记录原始 VLA 动作、残差动作和执行结果，分析残差是否真实减少末端误差、修正接触位置，还是仅仅碰巧改变了动作幅度。

## 十四、常见误区

**误区一：残差越小，方法就越安全。** 小残差只能限制局部动作幅度，不能自动保证累计轨迹安全或满足接触力约束。

**误区二：训练时 Critic 用了真实部署不可见的状态，就是数据泄漏。** 非对称 Actor-Critic 本身是合法的训练机制，但必须确保 Actor 推理时不依赖特权信息。

**误区三：潜空间分布对齐就是状态完全对齐。** 统计匹配不保证每个样本具有相同的任务语义和物理状态。

**误区四：真机无需在线 RL，就是无需真实数据。** 数字孪生重建、VLA 微调和潜空间映射仍可能依赖真实采集数据。

**误区五：残差 RL 一定比完整 VLA 后训练更好。** 当任务需要大幅改变策略结构、目标理解或长时序规划时，局部纠偏可能不足以解决问题。

## 十五、课后思考题

**题目 1：数学与控制**

假设原始归一化动作 $a^0=0.6$，残差输出 $u=0.8$，残差系数 $\alpha=0.1$。计算最终动作。

若动作上限为 0.65，采用裁剪之后结果是多少？裁剪操作会如何影响残差 Actor 的梯度以及真实执行时的动作分布？

**题目 2：科研实验设计**

某残差策略在仿真中达到 95% 成功率，真机只有 20%。你如何通过三个独立实验，分别排查 VLM 潜空间偏移、接触动力学失配，以及控制接口和动作归一化错误？

要求每组实验尽量只改变一个因素，且报告可量化的诊断指标。

## 十六、参考文献

1. Silver, T. et al. *Residual Policy Learning*\. 2018. [残差策略经典论文](<https://arxiv.org/abs/1812.06298>)
2. Johannink, T. et al. *Residual Reinforcement Learning for Robot Control*\. ICRA 2019.
3. Fujimoto, S. et al. *Addressing Function Approximation Error in Actor-Critic Methods*\. ICML 2018. [TD3 论文](<https://arxiv.org/abs/1802.09477>)
4. Cuturi, M. *Sinkhorn Distances: Lightspeed Computation of Optimal Transportation Distances*\. NeurIPS 2013. [最优传输论文](<https://arxiv.org/abs/1306.0895>)
5. Saito, N. et al. *VLaRL: Augmenting Vision-Language-Action Models with Simulation-Trained Latent-Conditioned Residual RL*\. arXiv, 2026-09-25. [最新案例论文全文与原始图表](<https://arxiv.org/html/2609.30868v1>)

---

**一句话总结：** 残差强化学习通过在冻结 VLA 上叠加小幅动作纠偏，将任务理解与精细执行分开优化；潜空间对齐则帮助仿真训练的残差策略迁移到真实机器人，但表征相似不等于物理动力学一致，真实部署仍必须验证控制稳定性与接触安全性。
