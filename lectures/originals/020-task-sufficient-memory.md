# 第020讲｜长时序 VLA 的任务充分记忆：信息瓶颈、Memory-First 训练与记忆可信度

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

2026 年 11 月 2 日

难度 ★★★★☆  约 15–20 分钟  前置：POMDP、KL 散度、JEPA、VLA、Dual Control

前几讲已经建立了一条控制与推理链条：世界模型预测未来，MPC/MPPI 选择动作，CVaR 处理风险，Dual Control 通过动作主动获取信息。

今天研究它们共同依赖的一个问题：**机器人如何在有限记忆容量下，长期保留真正影响未来动作的信息？**

这不仅涉及 Memory 的容量，也涉及记忆应该保留什么、如何训练，以及策略是否真正使用记忆。今天以信息瓶颈理论为基础，分析两篇 2026 年 10 月的新论文：Mem4Act 与 CogMemory。

## 一、为什么长时序操作不是简单增加图像窗口？

设机器人需要完成任务：先观察红色积木的位置，随后遮盖积木、移动容器，最后将红色积木取出。

当积木被遮挡后，当前 RGB 图像已经无法恢复之前看到的颜色和位置。对于没有历史状态的策略，两个不同任务历史可能生成几乎相同的当前观测，却需要执行不同动作。

同一当前观测，不同历史对应不同正确动作

教学自绘：示意部分可观测任务中历史信息的决策作用，并非论文原图。

传统策略可以增加 Observation Horizon，例如把最近 2 帧扩展到 32 帧。但这有三个问题：历史可能长达上千帧，窗口会遗漏早期事件；重复图像包含大量无关信息；而且增加输入长度并不保证网络真正利用关键历史。

因此，Memory 研究的核心不是储存尽可能多的图像，而是构造**对未来控制决策足够充分、又尽可能紧凑的历史表示**。

## 二、数学基础：什么叫任务充分记忆？

### 2.1 从完整历史到紧凑状态

定义历史：

$$
\mathcal H_t=(o_0,a_0,o_1,\ldots,a_{t-1},o_t)
$$

其中 $o_t$ 是当前观测，$a_t$ 是机器人动作。

使用记忆编码器：

$$
\boxed{M_t=f_\phi(\mathcal H_t)}
$$

将不断增长的历史压缩为固定数量的记忆 token：

$$
M_t\in\mathbb R^{S\times d}
$$

其中 $S$ 是 token 数量，$d$ 是隐空间维度。

动作块策略可以表示为：

$$
\mathcal A_t\sim\pi_\theta(\cdot\mid o_t,L,M_t)
$$

$L$ 是任务语言指令，$\mathcal A_t$ 是未来动作序列。

在第 001 讲 POMDP 中，真实的后验信念 $b_t(s)$ 在已知马尔可夫模型、正确更新及其他标准假设下，是历史的充分统计量。可学习记忆 $M_t$ 则尝试以有限维表示近似这种作用，但它不一定对应完整的概率信念。

### 2.2 充分性到底如何定义？

设 $Y_t$ 表示影响未来决策的目标变量，例如隐藏物体位置、已完成步骤、未来子目标或者某种任务结果。

理想情况下：

$$
\boxed{
p(Y_t\mid\mathcal H_t,C_t)
=
p(Y_t\mid M_t,C_t)
}
$$

其中 $C_t=(o_t,L)$ 是当前可直接使用的上下文。

这意味着在预测 $Y_t$ 时，记忆已经保留了完整历史能够提供的全部相关信息。

注意，**某一个 $Y_t$ 的充分性不等于对任意机器人任务都充分**。如果只让记忆保留物体颜色，却遗漏摩擦系数，它可能适合颜色分类，但不适合接触操作。

这就产生一个重要研究问题：我们究竟应该根据什么训练信号，决定记忆保留哪些信息？

## 三、核心理论：Information Bottleneck 信息瓶颈

### 3.1 压缩与保留是一对矛盾

信息瓶颈理论希望构造表示 $M$，让它既保留与任务目标 $Y$ 相关的信息，又尽量减少对原始历史 $\mathcal H$ 的依赖。

给定当前上下文 $C$，可提出目标：

$$
\boxed{
\max_\phi\ 
I(M;Y\mid C)
-\beta I(M;\mathcal H\mid C)
}
$$

这里：

- $I(M;Y\mid C)$ 衡量记忆保留多少任务相关信息。
- $I(M;\mathcal H\mid C)$ 衡量记忆从历史中编码了多少信息。
- $\beta$ 是压缩强度，越大越偏向紧凑表示。

它不是简单让记忆的信息熵越低越好，而是要求保留**能改变未来决策的历史信息**。

根据数据处理不等式：

$$
I(M;Y\mid C)\leq I(\mathcal H;Y\mid C)
$$

因为 $M$ 由历史编码产生，单纯压缩无法创造原始历史中不存在的任务信息。

### 3.2 为什么可以使用 KL 正则近似？

直接优化互信息通常难以实现。引入随机记忆编码器：

$$
q_\phi(M\mid\mathcal H,C)
$$

再引入一个简化先验 $r(M\mid C)$。

可以推导：

$$
\begin{aligned}
&\mathbb E_{C,\mathcal H}
D_{\mathrm{KL}}\big(q_\phi(M\mid\mathcal H,C)\|r(M\mid C)\big)\\
&=I(M;\mathcal H\mid C)
+\mathbb E_C D_{\mathrm{KL}}\big(q_\phi(M\mid C)\|r(M\mid C)\big)
\end{aligned}
$$

第二项非负，因此：

$$
\boxed{
I(M;\mathcal H\mid C)
\leq
\mathbb E_{C,\mathcal H}
D_{\mathrm{KL}}(q_\phi(M\mid\mathcal H,C)\|r(M\mid C))
}
$$

也就是说，**KL 正则可以作为信息压缩项的可优化上界**。

对于保留任务相关信息的目标，可训练一个预测器 $p_\psi(Y\mid M,C)$，使用交叉熵作为条件熵的上界：

$$
\mathcal L_{\mathrm{task}}
=\mathbb E[-\log p_\psi(Y\mid M,C)]
$$

组合后得到一种通用的变分信息瓶颈训练形式：

$$
\boxed{
\mathcal L_{\mathrm{VIB}}
=
\mathcal L_{\mathrm{task}}
+\beta\mathbb E[D_{\mathrm{KL}}(q_\phi\|r)]
}
$$

这是教学上的通用推导，不等同于下文两篇论文的具体全部损失函数。

### 3.3 高斯记忆的 KL 如何实际计算？

假设记忆分布为对角高斯：

$$
q_\phi(z\mid\mathcal H)
=\mathcal N(\mu_\phi,\operatorname{diag}(\sigma_\phi^2))
$$

参考先验为 $\mathcal N(0,I)$。

其 KL 散度可解析计算：

$$
\boxed{
D_{\mathrm{KL}}(q_\phi\|\mathcal N(0,I))
=
\frac12\sum_{j=1}^{d}
\left(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\right)
}
$$

利用重参数化技巧：

$$
z=\mu_\phi+\sigma_\phi\odot\epsilon,\qquad
\epsilon\sim\mathcal N(0,I)
$$

就能对记忆编码器进行梯度训练。

不过，第 014 讲提到的 Posterior Collapse 在这里同样重要：如果 KL 权重过强，记忆可能接近先验，从而丢失任务关键历史信息。

**所以记忆压缩与记忆保真必须联合评价。**

## 四、数值例子：需要多少容量才能记住动作历史？

考虑机器人需要将红色积木揭开三次，之后再进行放置。

若任务总共需要揭开三次，则记录已完成次数只需表示四个状态：

$$
n_t\in\{0,1,2,3\}
$$

理论上最少需要：

$$
\log_2 4=2\text{ bits}
$$

便能无损记录这个计数变量，而没有必要持续保留全部 RGB 帧。

再考虑一个简单的指数衰减记忆：

$$
m_t=\rho m_{t-1}+(1-\rho)x_t
$$

假设 $\rho=0.9$，关键事件发生后，后续输入不再携带该事件的信息，则它在记忆中的历史影响会按 $\rho^k$ 衰减。



| 关键事件之后的时间步 | 相对历史贡献 |
| --- | --- |
| 0 | 100% |
| 10 | 34.87% |
| 20 | 12.16% |
| 30 | 4.24% |
| 40 | 1.48% |
| 50 | 0.52% |

*教学构造的线性衰减示例；不是任何 VLA 模型的实际记忆保留率*



50 步后：

$$
0.9^{50}\approx0.00515
$$

即初始影响只剩约 0.52%。

这说明为什么简单的递归平滑或有限上下文可能丢失早期事件。但实际神经网络可以通过门控、事件触发写入等机制避免这种固定衰减，不能把该数值直接作为真实 VLA 的记忆能力估计。

另一个重要结论是：**只监督当前动作，未必能训练出正确记忆**。两个历史在当前时刻可能执行相同动作，但数十步后才需要依赖不同的早期信息。因此，记忆学习需要补充面向历史的监督信号。

## 五、三种主要记忆架构

| 架构 | 记忆机制 | 优点 | 核心限制 |
|--------|--------|--------|--------|
| 历史帧缓存 | 储存最近或采样后的 RGB/token | 简单，保留原始证据 | 长历史成本大，可能遗漏事件 |
| 固定潜在记忆 | 用 $S$ 个 latent slots 压缩历史 | 策略输入容量可控 | 压缩可能丢失细节 |
| 递归/SSM 记忆 | 不断更新内部状态 | 适合在线增量更新 | 信息覆盖与遗忘仍需训练验证 |

特别注意，固定数量的记忆 token 只保证**记忆到策略的接口大小固定**。如果记忆编码器每次仍需要扫描完整历史，整个系统的内存和计算复杂度不一定是常数。

### 5.1 动态检索：存下来还不够

设当前 action expert 的查询特征为 $Q_t$，记忆 token 为 $M_t$，可以通过 Cross-Attention 检索历史信息：

$$
R_t=
\operatorname{softmax}
\left(
\frac{Q_tM_t^\top}{\sqrt d}
\right)M_t
$$

再用门控控制记忆对动作生成的影响，例如：

$$
\widetilde Q_t=
Q_t+
\sigma(W_g[Q_t;R_t])\odot W_rR_t
$$

这样策略可以在普通动作中主要依赖当前观测，而在遮挡或需要回忆时增强历史依赖。

然而，门控不能自动判断记忆是否正确。错误记忆可能被高度信任，反而比没有记忆更危险。

---

## 六、最新论文案例一：Mem4Act

2026 年 10 月 15 日 · arXiv 预印本 · UCLA / North Carolina State University

**[Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation](<https://arxiv.org/abs/2610.22323>)**

作者 Yun Zhang、Zhiyu Huang、Tianhui Cai、Chen Tang、Wei Wang、Jiaqi Ma。该研究在 29 个仿真与真实机器人记忆任务上评估，强调三个问题：历史覆盖、记忆内容与实际使用。

### 6.1 原论文方法图

## Mem4Act — 原始 Figure 2

App source (HTML and JavaScript)

![Mem4Act original Figure 2, visual history encoding, multi-granularity temporal reads, semantic QA and DINO supervision, memory-conditioned action and two-stage training](<https://arxiv.org/html/2610.22323v1/figure2.png>)

原图来源：Zhang et al., arXiv:2610.22323v1, Figure 2。[直接打开作者原图](<https://arxiv.org/html/2610.22323v1/figure2.png>)；[查看原始 Figure 1（动机图）](<https://arxiv.org/html/2610.22323v1/figure1.png>)。

### 6.2 它具体如何实现？

首先，模型使用共享的 SigLIP 视觉编码器提取历史图像特征，并与本体状态、相对时间和执行阶段信息结合。

接下来，使用多粒度时间注意力构造记忆。默认分层结构为：

$$
32\longrightarrow16\longrightarrow8
$$

意味着从较细的时间窗口逐渐汇聚到更广的时间窗口，最终输出固定的 512 个记忆 token。这里的数字是时间窗口数量，不是 action horizon。

其次，使用两种互补记忆监督：

$$
\mathcal L_{\mathrm{mem}}
=\lambda_{\mathrm{QA}}\mathcal L_{\mathrm{QA}}
+\lambda_{\mathrm{DINO}}\mathcal L_{\mathrm{DINO}}
$$

QA 监督记忆保存“什么事情发生过、任务进行到哪里”等语义事实；DINO 特征重建监督历史关键帧中的视觉与空间信息。

最后采取 Memory-First 两阶段训练：

$$
\mathcal L_1=\mathcal L_{\mathrm{mem}}
$$

$$
\mathcal L_2=
\lambda_{\mathrm{act}}\mathcal L_{\mathrm{act}}
+\mathcal L_{\mathrm{mem}}
$$

第一阶段先让记忆学会表示历史，第二阶段再联合训练动作策略，并使用较低学习率继续调整记忆。这避免了策略训练早期完全依赖当前图像、忽视尚未成熟的 Memory 模块。

### 6.3 主要实验与公平性

RoboMME · 16 任务

# 49.88%

\+5.37 pp

对比 FrameSamp+Modul

RMBench · 9 任务

# 61.0%

\+12.3 pp

对比 NativeMEM

真机 · 4 任务

# 81.5%

\+39.5 pp

对比 MME-VLA

来自论文 Table 1–3；三组任务、基线和协议不同，不能横向把这些百分比当成同一个统一基准。RoboMME 每任务 50 次、RMBench 每任务 100 次、真机每任务 50 次评测。

需要注意，RMBench 上 Mem4Act 采用跨任务联合训练，而部分基线采用任务独立模型；因此这项比较还包含训练范式差异，不能将全部收益归因于某一个记忆模块。

### 6.4 最值得研究的实验：记忆干预

Mem4Act 不仅报告成功率，还进行了 Memory Intervention：**保留正确当前观测、机器人状态及指令，但把历史换成同一任务另一条轨迹的历史。**



| setting | RoboMME 成功率 |
| --- | --- |
| 正确历史 | 49.88% |
| 删除记忆 | 33.75% |
| 错误历史 | 16.13% |



论文 Table 5(b)，采用两阶段训练、记忆学习率为动作学习率 0.1 倍的配置。

这组结果十分有启发性：

正确历史达到 49.88%，删除记忆下降到 33.75%，而**错误历史进一步下降到 16.13%**。

它说明策略确实利用了历史信息，但也暴露了潜在风险：错误记忆可能比没有记忆还糟糕。这个实验验证了历史利用程度，却不单独证明模型对所有记忆都进行了可靠的置信度判断。

## 七、最新论文案例二：CogMemory

2026 年 10 月 25 日 · arXiv 预印本 · 四川大学 / A\*STAR

**[Variational Cognitive Memory Abstraction for Long-Horizon Vision-Language-Action Models](<https://arxiv.org/abs/2610.34251>)**

这篇论文更直接对应今天的信息瓶颈理论。它采用 Selective SSM、多个记忆槽位和变分信息压缩，使用 Cross-Attention 加门控方式向 VLA 动作生成器提供历史信息。

## CogMemory — 原始 Figure 2

App source (HTML and JavaScript)

![Original CogMemory Figure 2, selective state space model, multi-head pooling, variational information compression, cross-attention retrieval and gated action fusion](<https://arxiv.org/html/2610.34251v1/framework.png>)

原图来源：Liu et al., arXiv:2610.34251v1, Figure 2。[查看作者原始方法图](<https://arxiv.org/html/2610.34251v1/framework.png>)。

CogMemory 的变分压缩采用：

$$
q(z_k\mid m_k)=\mathcal N(\mu_k,\sigma_k^2)
$$

并在动作损失外加入：

$$
\mathcal L=
\mathcal L_{\mathrm{action}}
+\lambda\sum_kD_{\mathrm{KL}}(q(z_k\mid m_k)\|p(z_k))
$$

这与 Mem4Act 的 QA+DINO 双重监督不同。**两篇论文解决的问题相似，但损失设计并不相同。**

CogMemory 报告仅增加约 345 万参数，在 LIBERO 五个评测套件上的平均成功率达到 97.6%，其中 Long-10 为 97.1%、Long-90 为 96.9%；在 CALVIN 上也报告了序列任务完成长度改善。

不过，这些结果主要来自仿真基准，并不能直接证明其真机长时序表现。论文部分历史基线的 LIBERO 平均分还因评测套件覆盖不完全而采用不同分母，跨方法比较时需要检查各套件的完整结果，而不能只看总体平均值。

### 两篇论文给出的不同研究启示

Mem4Act 侧重如何通过历史 QA、视觉特征重建和先训练记忆的策略，确保记忆具备任务内容并被策略利用。

CogMemory 则侧重如何通过选择性状态空间建模、记忆槽位与变分约束，构造轻量、可检索的潜在记忆。

由此可见，Memory 的科研价值不能单独用“记忆 token 数量”来衡量，而应该同时评价它的信息覆盖、任务有效性、使用程度和错误记忆风险。

## 八、机器人科研：如何验证 Memory 是否真的有用？

对于双臂操作、长时序 VLA 和世界模型研究，建议设计以下统一评测协议：

| 实验维度 | 对照设置 | 主要指标 |
|--------|--------|--------|
| 记忆容量 | 0、128、256、512、1024 tokens | 成功率、显存、延迟 |
| 时间覆盖 | 最近帧、均匀采样、多尺度聚合 | 早期事件召回率 |
| 训练目标 | 仅动作、+QA、+特征重建、联合 | 任务成功率 |
| 记忆干预 | 正确历史、删除、跨轨迹替换 | 记忆依赖度 |
| 长时序泛化 | 训练长度、2 倍、4 倍历史长度 | 成功率随时长变化 |
| 失效恢复 | 记忆污染、历史缺失、错误事件 | 误动作率、恢复时间 |

实验中尤其应设计“相同当前观测、不同历史目标”的配对任务，否则当前图像可能已经足以完成决策，导致 Memory 的作用被掩盖。

还要防止数据泄漏：在时间步 $t$ 构造记忆时，绝不能读取未来关键帧或未来任务结果。否则离线指标可能很好，但部署时不可复现。

### Memory 与世界模型如何互补？

Memory 回答的是：

$$
\text{过去发生了什么？}
$$

World Model 回答的是：

$$
\text{如果继续执行动作，未来可能发生什么？}
$$

一个可能的联合建模方案是：

$$
M_t=f_\phi(\mathcal H_t)
$$

$$
\hat z_{t+k+1}
=F_\theta(\hat z_{t+k},a_{t+k},M_t)
$$

其中 $M_t$ 提供历史上下文，世界模型预测未来状态。

这样，接触失败、物体滑动或动作块执行过程中出现的异常事件可以被编码到历史记忆，并影响后续预测与重规划。

对于 动作块一致性验证 一类验证器，还可以研究：当当前视觉预测误差不大，但早期历史已经表明任务条件发生变化时，是否应该根据记忆调整动作块执行长度？

但这只是待验证的研究假设。需要通过相同模型容量、训练数据、VLA 查询预算和延迟约束下的消融，证明 Memory 确实贡献了独立收益。

## 九、常见误区与边界

**误区一：记忆越长越好。** 冗余历史可能干扰注意力，且增加计算成本。记忆容量应与任务的信息需求匹配。

**误区二：固定 token 数意味着恒定计算成本。** 如果记忆构造仍需要处理不断增长的历史，整个系统的复杂度可能继续增加。

**误区三：QA 准确率高就说明控制记忆好。** QA 与操作成功率之间还存在策略使用、几何细节、控制执行等环节。

**误区四：KL 正则可以自动保留任务信息。** KL 只提供压缩倾向，任务信息是否保留取决于训练目标、权重和模型容量。

**误区五：记忆干预导致成功率下降，就证明记忆完全正确。** 干预证明策略依赖历史，并不自动证明历史内容可靠；错误记忆的危害反而需要额外测试。

## 十、课后思考

**题目 1（数学）**：在变分信息瓶颈目标中，若增大 $\beta$，为什么可能同时降低冗余信息和任务成功率？试从 KL 正则、数据处理不等式与 Posterior Collapse 三个角度解释。

**题目 2（科研设计）**：设计一个具有遮挡与多轮抓取的双臂任务，在保留完全相同当前 RGB 图像的情况下，生成不同的历史序列。你如何验证一个 VLA 模型确实读取了历史，而不是仅利用场景偏差或语言提示？

## 参考文献

1. Tishby, Pereira &amp; Bialek. *The Information Bottleneck Method*\. Allerton Conference, 1999. [arXiv](<https://arxiv.org/abs/physics/0004057>)
2. Alemi et al. *Deep Variational Information Bottleneck*\. ICLR, 2017. [arXiv](<https://arxiv.org/abs/1612.00410>)
3. Zhang et al. *Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation*\. 2026-10-15. [论文及原始图表](<https://arxiv.org/abs/2610.22323>)
4. Liu et al. *Variational Cognitive Memory Abstraction for Long-Horizon Vision-Language-Action Models*\. 2026-10-25. [论文及原始图表](<https://arxiv.org/abs/2610.34251>)

---

**一句话总结：** 有效的长时序机器人记忆，不是尽可能完整地复现过去，而是以有限容量保存未来决策真正需要的信息，并证明策略能够正确使用这些信息。
