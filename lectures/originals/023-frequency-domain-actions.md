# 第023讲｜动作轨迹的频域建模：从 DCT 到 Frequency-Conditioned Flow Matching

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

2026 年 11 月 5 日

难度 ★★★★☆  预计 18–22 分钟  前置：Flow Matching、Action Chunking、傅里叶变换、VLA

上一讲介绍了 Q-Guided Flow，研究 Critic 如何指导 Flow Matching 生成更高价值的动作。本讲研究另一个同样重要的问题：

**如果机器人动作天然具有时间连续性，为什么 Flow Matching 仍然要从各时间步相互独立的高斯白噪声开始生成整段动作？**

机器人伸手抓取物体时，前期是平稳的大范围移动，后期则需要精细的末端修正。不同时间尺度上的动作变化具有不同能量分布。将它们统一当作无结构向量，可能增加学习难度。

今天从离散余弦变换（DCT）开始，推导动作轨迹的频率表示、谱匹配源分布、频率归一化损失，以及频域约束生成引导。最后结合 2026 年 9 月的论文 **FreqFM** 分析其真实收益与局限。

## 一、研究动机：动作并不是无结构向量

设 VLA 输出动作块：

$$
A_t=[a_t,a_{t+1},\ldots,a_{t+H-1}]
\in\mathbb R^{H\times D}
$$

其中 $H$ 是动作块长度，$D$ 是每一步动作的维度。

对于机械臂末端位置、关节角或速度指令，相邻时刻往往高度相关。

同一段机器人运动，可以分解为不同频率的变化

教学自绘：低频控制运动趋势，高频反映快速修正。实际机器人还会出现非周期动作、接触切换与突变。

这里最关键的是区分两种时间：

- 物理控制时间 $h$：机器人从动作 $a_t$ 执行到 $a_{t+h}$。
- Flow 生成时间 $\tau$：噪声通过神经网络速度场逐步变成动作，$\tau\in[0,1]$。

本讲讨论的“动作频率”，是沿着**物理动作序列的时间轴**做频率分析，不是 Flow ODE 生成时间的频率。

## 二、数学基础：DCT 如何表示机器人动作？

### 2.1 离散余弦变换

对于长度为 $H$ 的一维动作序列 $a_h$，采用正交归一化 DCT-II：

$$
\boxed{
\tilde a_k=
\alpha_k\sum_{h=0}^{H-1}
a_h\cos\left[
\frac{\pi}{H}\left(h+\frac12\right)k
\right]
}
$$

其中：

$$
\alpha_k=
\begin{cases}
\sqrt{1/H},&k=0\\
\sqrt{2/H},&1\leq k<H
\end{cases}
$$

$\tilde a_k$ 为频率系数，$k=0,\ldots,H-1$。

- $k=0$：直流分量，与动作序列的平均水平有关。
- 较小的 $k$：描述平缓的整体运动趋势。
- 较大的 $k$：描述快速变化、转折与细节。

定义正交 DCT 矩阵 $C\in\mathbb R^{H\times H}$，则：

$$
\boxed{
\tilde A=CA,\qquad A=C^\top\tilde A
}
$$

由于 $C^\top C=I$，有 Parseval 等式：

$$
\boxed{\|A\|_F^2=\|\tilde A\|_F^2}
$$

也就是说，正交 DCT 本身不损失信息，也不会自动让动作更平滑。只有当我们截断、抑制或重新加权特定频率时，动作才会改变。

### 2.2 频率和机器人控制频率有什么关系？

DCT-II 的第 $k$ 个基函数，对应近似物理频率：

$$
f_k\approx\frac{k f_s}{2H}
$$

其中 $f_s$ 为机器人动作采样频率。

例如：机器人以 20 Hz 输出动作，动作块长度 $H=10$。

| DCT 频率 bin | 近似物理频率 | 直观含义 |
|--------|--------|--------|
| $k=0$ | 0 Hz | 平均动作水平 |
| $k=1$ | 1 Hz | 缓慢变化 |
| $k=5$ | 5 Hz | 中等速度修正 |
| $k=9$ | 9 Hz | 接近采样上限的快速变化 |

此处 10 个动作覆盖约 0.5 秒，Nyquist 频率为 10 Hz。

因此，**相同的 DCT bin 在不同控制频率和动作块长度下，不代表相同的物理频率**。跨机器人比较动作频谱时，必须同时核对 $f_s$ 与 $H$。

## 三、从动作数据中估计功率谱

针对每个频率 $k$ 和动作维度 $d$，定义经验二阶矩：

$$
\boxed{
P_{k,d}
=
\mathbb E_{\tilde A\sim\mathcal D}
[\tilde A_{k,d}^{\,2}]
}
$$

其均方根尺度为：

$$
A_{k,d}^{\mathrm{RMS}}=\sqrt{P_{k,d}}
$$

注意，此处 $P_{k,d}$ 是**原始二阶矩**，并不总等于方差：

$$
P_{k,d}
=
\operatorname{Var}(\tilde A_{k,d})
+
\big(\mathbb E[\tilde A_{k,d}]\big)^2
$$

这一点对理解后面的谱匹配源分布非常重要。

### 3.1 真实机器人动作的频谱是什么样？

**FreqFM 论文 Figure 1 · 作者原始实验图**

## FreqFM Figure 1 — 实测动作功率谱

App source (HTML and JavaScript)

![Original Figure 1 of FreqFM showing DCT power spectra for LIBERO, VLA-Arena and AgiBot A2](<https://paper-assets.alphaxiv.org/figures-normalized/figures/2609.10405v1/t1_strip_1col_b.png>)

原图：Niu et al., *FreqFM*, arXiv:2609.10405v1, Figure 1。[查看高清原图](<https://paper-assets.alphaxiv.org/figures-normalized/figures/2609.10405v1/t1_strip_1col_b.png>)。

论文在 LIBERO、VLA-Arena 和 AgiBot A2 数据上统计动作频谱。报告显示，真实机器人数据的功率动态范围超过七个数量级，最低三个频率 bin 集中了超过 99.9% 的动作能量。

这说明标准 Flow Matching 的一个潜在不足：输入源分布通常采用白噪声，而目标动作数据具有强烈的低频能量集中结构。

但也必须注意：**低频能量很大，不意味着高频信息不重要。** 低能量的末端微调可能恰恰决定插入、接触或精确抓取是否成功。

## 四、核心推导：为什么要改变 Flow Matching 的噪声源？

### 4.1 标准 Flow Matching 的问题

上一讲使用线性概率路径：

$$
z_\tau=(1-\tau)z_0+\tau z_1
$$

其中 $z_0\sim\mathcal N(0,I)$，目标 $z_1=\tilde A$。

目标速度为：

$$
u_\tau=z_1-z_0
$$

对于某个频率维度，假设 $z_0$ 与 $z_1$ 独立，源分布均值为零，而目标二阶矩为 $P$。

则：

$$
\mathbb E[z_\tau^2]
=
(1-\tau)^2+\tau^2P
$$

如果低频目标功率为 $P=100$，高频目标功率为 $P=0.01$，那么初始白噪声却令两个频率的功率都等于 1。

这意味着在生成过程中，神经网络需要同时学习各频率的目标内容，以及截然不同的尺度变化。

### 4.2 谱匹配源分布

FreqFM 改为：

$$
\boxed{
\tilde z_{0,k,d}
=
\sqrt{P_{k,d}}\epsilon_{k,d},
\qquad
\epsilon_{k,d}\sim\mathcal N(0,1)
}
$$

于是：

$$
q_0=\mathcal N(0,\operatorname{diag}(P))
$$

对每个频率：

$$
\mathbb E[\tilde z_0^2]=P
$$

在线性 Flow 路径上：

$$
\begin{aligned}
\mathbb E[\tilde z_\tau^2]
&=(1-\tau)^2\mathbb E[\tilde z_0^2]
+\tau^2\mathbb E[\tilde z_1^2]\\
&\quad+2\tau(1-\tau)\mathbb E[\tilde z_0\tilde z_1]
\end{aligned}
$$

由于源样本独立于目标，且源均值为零，交叉项为零，因此：

$$
\boxed{
\mathbb E[\tilde z_\tau^2]
=
\big[(1-\tau)^2+\tau^2\big]P
}
$$

最重要的是：所有频率现在共享同一个时间缩放因子。

即：

$$
\frac{\mathbb E[\tilde z_{\tau,k_1}^2]}
{\mathbb E[\tilde z_{\tau,k_2}^2]}
=
\frac{P_{k_1}}{P_{k_2}}
$$

相对功率谱在参考路径上保持不变。

这不是说网络无需学习轨迹结构，而是源与目标的尺度匹配程度更高，降低了生成过程中的频率尺度变化负担。

### 4.3 数值例子：两种源分布的区别

考虑两个频率 bin：

$$
P_{\mathrm{low}}=1,\qquad
P_{\mathrm{high}}=0.01
$$

在生成中点 $\tau=0.5$：

|  | 白噪声源 | 谱匹配源 |
|--------|--------|--------|
| 低频中间功率 | 0.5000 | 0.5000 |
| 高频中间功率 | 0.2525 | 0.0050 |
| 低频/高频功率比 | 约 1.98 | 100 |

目标频谱的功率比是 100。谱匹配源从生成开始就保持这个比例，而白噪声源需要在积分过程中大幅改变频谱结构。

上述为理论计算示例，不是论文实测数据。

## 五、第二个机制：PSD 归一化训练损失

即使源分布进行了谱匹配，普通 MSE 仍可能被高功率频率主导：

$$
\mathcal L_{\mathrm{FM}}
=
\sum_{k,d}
\left(
v_{\theta,k,d}-u_{k,d}
\right)^2
$$

假设低频回归误差为 0.1，高频误差为 0.01，则二者平方损失相差 100 倍。

但这种差异不一定意味着低频学得更差，也可能仅仅反映频率本身的尺度不同。

### 5.1 频率尺度归一化

令：

$$
\ell_{k,d}
=
(v_{\theta,k,d}-u_{k,d})^2
$$

FreqFM 引入：

$$
\boxed{
\bar\ell_{k,d}
=
\frac{\ell_{k,d}}
{(P_{k,d}+\varepsilon)^\rho}
}
$$

其中 $\varepsilon>0$ 防止零功率频率产生数值问题，$\rho$ 控制频谱归一化强度。

论文默认：

$$
\rho=0.25
$$

而不是直接取 $\rho=1$。这是为了缓和低频主导，同时避免对能量极小的高频项过度放大。

### 5.2 多任务不确定性加权

FreqFM 还为每个频率与动作维度学习一个对数尺度 $s_{k,d}$：

$$
\boxed{
\mathcal L_{\mathrm{freq}}
=
\sum_{k,d}
\left[
\frac12e^{-s_{k,d}}\bar\ell_{k,d}
+\frac12s_{k,d}
\right]
}
$$

这一形式与基于高斯似然的多任务权重学习有关。

第一项控制残差损失，第二项防止通过无限增大尺度来消除残差惩罚。

需要特别注意：在无限制优化每个 $s_{k,d}$ 的理想条件下，尺度参数可能抵消固定的损失重加权。因此，频谱归一化的重要实际作用在于**有限训练过程中的梯度预条件、初始化和优化动态**，不能把它解释为无条件保证所有频率具有相同最终权重。

## 六、第三个机制：Spectral Transport-Budgeted CFG

上一讲 Q-Guided Flow 研究的是如何用 Critic 价值梯度改善生成动作。

本讲的 FreqFM 使用另一类引导：Classifier-Free Guidance（CFG）。

设条件速度与无条件速度为：

$$
v_{\mathrm{cond}},\quad v_{\mathrm{uncond}}
$$

标准 CFG 可以写为：

$$
v_{\mathrm{CFG}}
=
v_{\mathrm{cond}}
+\lambda_0(v_{\mathrm{cond}}-v_{\mathrm{uncond}})
$$

其中 $\lambda_0\geq0$ 是额外引导强度。

问题在于，所有频率使用相同的 $\lambda_0$，可能让高频动作出现相对于其自然尺度过大的修正。

### 6.1 从参考速度推导频率尺度

在谱匹配源与目标独立时，目标 Flow 速度为：

$$
\tilde u=\tilde z_1-\tilde z_0
$$

因此：

$$
\boxed{
\mathbb E[\tilde u_{k,d}^2]=2P_{k,d}
}
$$

这意味着不同频率的自然传输速度也有各自的尺度。

定义：

$$
M_k=\operatorname{diag}_d(P_{k,d}+\varepsilon)
$$

以及参考预算半径：

$$
R_k^2=
2\sum_d\frac{P_{k,d}}{P_{k,d}+\varepsilon}
$$

若忽略极小稳定项，$R_k^2\approx2D_f$，其中 $D_f$ 是参与频率建模的平滑动作维度数。

### 6.2 引导残差投影

定义频率 $k$ 下的原始 CFG 残差：

$$
w_{0,k}
=
\lambda_0(v_{\mathrm{cond},k}-v_{\mathrm{uncond},k})
$$

其归一化长度：

$$
b_k=\sqrt{w_{0,k}^{\top}M_k^{-1}w_{0,k}}
$$

令 $\beta$ 为无量纲预算系数，FreqFM 对残差做径向裁剪：

$$
\boxed{
w_k^*=
\min\left(1,\frac{\beta R_k}{b_k}\right)w_{0,k}
}
$$

当 $b_k=0$ 时，残差保持为零。

最终：

$$
v_{\mathrm{guided},k}
=
v_{\mathrm{cond},k}+w_k^*
$$

本质上：**让不同频率的额外引导在各自自然传输尺度下使用可比较的预算。**

### 6.3 直觉数值例子

取单维动作、$\beta=0.5$、稳定项忽略，假设两个频率的原始引导残差均为 $0.4$。

低频 $P=1$ 时，允许的最大残差约为：

$$
0.5\sqrt{2P}=0.707
$$

因此保留 $0.4$。

高频 $P=0.01$ 时，允许的最大残差约为：

$$
0.5\sqrt{0.02}=0.0707
$$

因此残差由 $0.4$ 裁剪为约 $0.071$。

这样就能避免用同样的绝对引导幅度去扰动自然能量很小的高频动作。

但这只控制额外 CFG 引导，并不自动限制最终机器人动作的关节速度、加速度、碰撞或接触力。

---

## 七、最新论文案例：FreqFM

2026 年 9 月 9 日 · arXiv v1 预印本 · AGIBOT / 西安交通大学

**[Frequency-Conditioned Flow Matching for Vision-Language-Action Models](<https://arxiv.org/abs/2609.10405>)**

作者：Haochen Niu、Shengye Dong、Hao Liu、Peiwen Lin、Wang Chuang。

### 7.1 论文原始方法图

## FreqFM · 原始 Figure 2 方法架构

App source (HTML and JavaScript)

![FreqFM Figure 2: Spectrum-Matched Source, PSD-Normalized Adaptive Objective, and Spectral Transport-Budgeted CFG](<https://paper-assets.alphaxiv.org/figures-normalized/figures/2609.10405v1/system.png>)

作者原图：Niu et al., arXiv:2609.10405v1, Figure 2。[查看原始高清方法图](<https://paper-assets.alphaxiv.org/figures-normalized/figures/2609.10405v1/system.png>)。

这张图可以分为三部分：

| 模块 | 作用于 Flow 的哪个阶段 | 解决什么问题 |
|--------|--------|--------|
| Spectrum-Matched Source | 噪声初始化 | 解决白噪声与动作谱尺度不匹配 |
| PSD-Normalized Objective | 训练损失 | 缓解低频大尺度对梯度的主导 |
| STB-CFG | 推理阶段 | 约束不同频率上的过大引导修正 |

论文没有修改原有 VLM Backbone，而是对 Flow Matching 动作生成专家的输入分布、目标函数与采样引导进行修改。

作者在 $\pi_0$ 与 $\pi_{0.5}$ 两种主干上进行了实验。配对的时间域 Flow Matching 基线与 FreqFM 使用相同的架构、数据、优化器和训练预算，这使频域改动的收益更容易隔离。

### 7.2 仿真实验结果

LIBERO-Plus：频域建模对扰动泛化的影响



| model | 时间域 Flow Matching | FreqFM |
| --- | --- | --- |
| π0 | 62.7% | 68.2% |
| π0.5 | 66.5% | 75.8% |

*论文 Table 2，LIBERO-Plus 七类扰动、四套件平均成功率；单位 %*



π0 主干提升

# \+5.5 pp

π0.5 主干提升

# \+9.3 pp

数据来源：论文 Table 2。pp 指百分点，不是相对增长百分比。

其他基准的结果也值得放在一起看：

| 基准 | 主干 | 时间域基线 | FreqFM |
|--------|--------|--------|--------|
| LIBERO | $\pi_0$ | 95.4% | 96.1% |
| LIBERO | $\pi_{0.5}$ | 96.7% | 97.9% |
| VLA-Arena | $\pi_0$ | 54.7% | 57.3% |
| VLA-Arena | $\pi_{0.5}$ | 64.0% | 68.2% |

这些数字来自同一论文，但 LIBERO、LIBERO-Plus 与 VLA-Arena 的任务定义及评测协议不同，不能把它们当作同一评测集下的直接对照。

尤其值得注意的是，FreqFM 并非在所有子任务都进步。

在 VLA-Arena 的 Extrapolation 类别中，某些子任务出现下降，例如 $\pi_{0.5}$ 主干的 Task Workflow 从 59.3% 下降到 55.3%。作者认为这与训练数据的固定频谱先验和测试任务所需动作分布不一致有关。

**这构成了一个非常重要的研究边界：频谱先验可以提高常见动作分布下的建模效率，也可能抑制分布外的新型动作模式。**

### 7.3 真机实验

**原论文 Figure 3 · AgiBot Expedition A2 实验平台及任务**

## FreqFM Figure 3 — AgiBot A2 Real Robot

App source (HTML and JavaScript)

![FreqFM original Figure 3: six AgiBot Expedition A2 humanoid real robot manipulation tasks](<https://paper-assets.alphaxiv.org/figures-normalized/figures/2609.10405v1/realworld.png>)

来源：Niu et al., arXiv:2609.10405v1, Figure 3。[查看原图](<https://paper-assets.alphaxiv.org/figures-normalized/figures/2609.10405v1/realworld.png>)。

论文使用 AgiBot Expedition A2 机器人，在六项任务上进行测试，涉及单臂操作、双臂操作与躯干协同。

每项任务 30 次试验，主要结果如下：

| 指标 | $\pi_{0.5}$ 基线 | FreqFM |
|--------|--------|--------|
| 六任务平均完整成功率 | 57.8% | 67.8% |
| 六任务平均子任务完成率 | 70.6% | 79.0% |
| Cup Stacking 完整成功率 | 30.0% | 53.3% |
| Folder Filing 完整成功率 | 53.3% | 66.7% |

在精确对齐任务中，频域方法获得更明显的提升。论文还报告，引入频率预算引导后，执行机械臂轨迹的平均绝对 jerk 从 0.442 降至 0.193，约减少 56%。这里的 jerk 使用论文定义的离散三阶差分指标，不能不经单位转换直接当作物理 $m/s^3$。

### 7.4 消融实验告诉我们什么？

在 $\pi_{0.5}$ 主干的 LIBERO-Plus 上：

| 方法配置 | 平均成功率 |
|--------|--------|
| 时间域 Flow Matching | 66.5% |
| 完整 FreqFM | 75.8% |
| 去除谱匹配源 | 71.6% |
| 去除自适应损失 | 72.2% |
| 去除传输预算 | 73.9% |

这说明在该设置下，三个模块都有贡献，其中谱匹配源分布是相对重要的组成部分。

然而论文没有为所有主要结果提供多随机种子置信区间，真机每项任务只有 30 次，因此不能把小幅提升自动视为具有充分统计显著性。

## 八、和 FAST、Q-Guided Flow 有什么区别？

上一讲的 Q-VGM 与本讲 FreqFM 虽然都改进 Flow Matching，但关注的维度不同。

| 方法 | 核心目标 | 改动位置 | 使用额外价值网络 |
|--------|--------|--------|--------|
| [FAST](<https://arxiv.org/abs/2501.09747>) | 压缩连续动作序列，构造离散动作 token | 动作编码 | 否 |
| [FreqFM](<https://arxiv.org/abs/2609.10405>) | 匹配频率统计、改善训练与生成 | Flow 源、损失、CFG | 否 |
| [Q-VGM](<https://arxiv.org/abs/2606.08015>) | 用价值梯度改进动作质量 | Flow 局部速度监督 | 是，训练时使用 |
| 普通平滑惩罚 | 限制动作的快速变化 | 损失或执行后处理 | 否 |

一个容易产生的误解是：FreqFM 不过是对动作进行低通滤波。

其实并不是。FreqFM 并未简单丢弃高频分量，反而希望更准确地学习低能量但有用的高频控制细节；它主要限制的是**相对频率尺度过大的额外引导**。

而普通低通滤波可能同时删掉关键的末端快速修正。

## 九、工程实现：如何在 WAM/VLA 数据集上验证？

对一套双臂操作数据，可采用以下实验流程。

### 9.1 数据频谱统计

先从示教数据中抽取固定长度的动作块，进行与模型训练一致的动作归一化。

对适合欧氏平滑建模的动作维度计算：

$$
\tilde A^{(i)}=CA^{(i)}
$$

$$
\hat P_{k,d}
=
\frac1N\sum_{i=1}^{N}
(\tilde A_{k,d}^{(i)})^2
$$

然后绘制 $\log_{10}(\hat P_{k,d}+\varepsilon)$，比较左右臂、位置、旋转和其他动作通道。

此处需要小心：关节位置、末端位置、关节速度、离散夹爪开合并不具有相同的频率结构。旋转还可能采用四元数或 SE(3) 表示，不能未经处理就对其所有坐标实施普通线性 DCT 并假定插值始终合法。

### 9.2 建议的最小实验

可以在同一动作生成模型上设置四种配置：

| 实验 | 源分布 | 训练损失 | 推理引导 |
|--------|--------|--------|--------|
| A 基线 | 白噪声 | 普通 FM MSE | 标准 CFG |
| B | 谱匹配源 | 普通 FM MSE | 标准 CFG |
| C | 谱匹配源 | PSD 归一化 | 标准 CFG |
| D 完整版 | 谱匹配源 | PSD 归一化 | STB-CFG |

所有实验应固定模型参数量、训练动作数据、归一化参数、迭代次数、生成 NFE（Number of Function Evaluations）以及评测任务。

重点记录任务成功率、动作跟踪误差、末端执行器轨迹平滑性、控制指令 jerk、生成延迟和推理 GPU 显存。

还要检查训练与评估的频谱差异，例如：

$$
D_{\mathrm{spec}}
=
\frac1{HD_f}
\sum_{k,d}
\left|
\log(\hat P^{\mathrm{test}}_{k,d}+\varepsilon)
-
\log(\hat P^{\mathrm{train}}_{k,d}+\varepsilon)
\right|
$$

该指标是可用于实验的建议性诊断指标，不是 FreqFM 论文规定的评测量。

如果 $D_{\mathrm{spec}}$ 增大时性能逐渐下降，便能为固定频谱先验的分布外失效提供更直接证据。

### 9.3 与 WAM 和 Q 引导流策略 如何结合？

一种可以探索的研究方案是：

$$
\text{History / Observation}
\rightarrow
\text{WAM / VLA Flow}
\rightarrow
\text{Frequency-conditioned Action}
$$

如果再加入 Q-Guided Flow，可以研究对 Critic 梯度形成的动作修正施加频谱约束：

$$
\Delta A_Q
\rightarrow
C\Delta A_Q
\rightarrow
\text{frequency-aware projection}
\rightarrow
C^\top\Delta\tilde A_Q
$$

但这必须区分两件事：

一是 Q 梯度方向能否提升实际回报；二是对该方向做频域裁剪后，是否仍能保留提升价值的关键动作细节。

**更平滑的动作不一定是更好的动作。** 对于快速抓取、敲击、脱困或接触切换，过度抑制高频可能降低成功率。

因此这种组合属于尚待验证的研究假设，而不是 FreqFM 或 Q-VGM 已经证明有效的联合算法。

## 十、常见误区与理论边界

**误区一：高频动作全是噪声。** 高频可能是传感噪声、控制震荡，也可能是必要的快速反馈修正。必须结合任务与动力学判断。

**误区二：DCT 自动保证动作平滑。** DCT 是可逆的线性变换。是否平滑取决于生成结果和频率处理方式。

**误区三：谱匹配等于学习完整时序分布。** FreqFM 使用的是逐频率逐维度的二阶矩，未显式拟合所有频率之间的协方差，也不等于完整动力学建模。

**误区四：频谱能量越接近训练集越好。** 对测试任务的新动作模式，强行匹配旧频谱可能造成负迁移。

**误区五：jerk 降低就是控制更安全。** 安全还涉及碰撞、接触力、关节极限、执行延迟和环境反馈。平滑性只是控制质量的一部分。

## 十一、课后思考题

**题目 1：数学推导**

假设某个 DCT bin 的目标二阶矩为 $P=0.04$，标准 Flow Matching 从单位白噪声出发。

分别计算 $\tau=0$、$\tau=0.5$、$\tau=1$ 时，白噪声源与谱匹配源对应的路径二阶矩。说明哪种方法能够保持频率间相对功率比例。

**题目 2：科研实验**

设计一个机械臂精密插入任务，比较标准 Flow、FreqFM 和简单低通滤波三种方法。如何通过末端定位误差、接触力、动作频谱和成功率，证明频域建模不是仅靠降低运动频率获得收益？

## 十二、参考文献

1. Ahmed, N., Natarajan, T. &amp; Rao, K. R. *Discrete Cosine Transform*\. IEEE Transactions on Computers, 1974. [原始 DCT 论文](<https://doi.org/10.1109/T-C.1974.223784>)
2. Lipman et al. *Flow Matching for Generative Modeling*\. ICLR, 2023. [论文](<https://arxiv.org/abs/2210.02747>)
3. Pertsch et al. *FAST: Efficient Action Tokenization for Vision-Language-Action Models*\. RSS, 2025. [论文](<https://arxiv.org/abs/2501.09747>)
4. Niu et al. *Frequency-Conditioned Flow Matching for Vision-Language-Action Models*\. arXiv, 2026-09-09. [最新论文及原始图表](<https://arxiv.org/abs/2609.10405>)
5. Wang et al. *Q-VGM: Q-Guided Value-Gradient Matching for Offline-to-Online RL of Flow-Matching VLA Policies*\. arXiv v5, 2026-09-17. [上一讲关联文献](<https://arxiv.org/abs/2606.08015>)

---

**一句话总结：** 机器人动作块具有显著的频率结构；FreqFM 利用动作功率谱同时调整 Flow 的初始噪声、训练损失和生成引导，使模型更合理地处理低频运动趋势与高频局部修正，但固定频谱先验的泛化能力仍需要谨慎验证。
