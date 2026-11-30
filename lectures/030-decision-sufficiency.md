# 第030讲｜世界模型的决策充分性与规划–学习闭环

> 历史合订本转录拆分版，来源：[021-030-pdf-transcription.md](../archive/021-030-pdf-transcription.md)。保留现存可提取正文，不是原聊天逐字记录；图表及部分公式可能缺失，未重新核实历史论文信息。

EMBODIED AI / LECTURE 030

第 030 讲 世界模型的决策充分性与规划–学习闭环
关键词：Mechanism/Response/Decision Sufficiency / Regret / TD-MPC / MPPI

30.1 研究背景：模型预测得越细，规划就越好吗？
第 012–020 讲研究了潜在动力学、RSSM、JEPA、MPC、MPPI 与任务充分记忆；第 021–029

讲进一步覆盖层级 RL、Q 引导、安全、认知不确定性和失败恢复。现在需要回答一个更加基本的研究问
题：机器人世界模型究竟应保留什么信息，才能帮助规划器选择正确动作？
假设一个双臂系统推杯子越过桌面，到达某个目标区域。完整世界模型可能预测杯子表面纹理、阴影、

各帧像素位置、接触震动和最终姿态；但如果任务只要求“杯子是否进入左侧区域”，许多外观细节不会
改变应选择的推动动作。反过来，在精密插入任务里，毫米级位置差异会改变最优控制，粗粒度表征就可
能失败。
因此，最好的世界模型不一定是图像重建误差最低的模型，也不是一概压缩到一个成功/失败 bit 的

模型，而是要与查询目标、候选动作集合、规划搜索阶段相匹配。这与信息瓶颈、任务充分统计量和决策
损失有深刻联系。

30.2 机制、响应与决策：三层充分性的形式化
用隐藏的物理机制 θ ∈ Θ 表示机器人和环境动力学参数；给定执行历史 ht = (o≤t, a<t)，世界模型产

生潜在状态 zt = Wψ(ht)。在物理机制 θ 下执行候选动作序列 A，得到真实后果 Y (A; θ)。规划查询 q 指
定动作后果的代价函数 ℓq(Y,A)：

Jq(A; θ) = ℓq(Y (A; θ), A).

A∗
q(θ;C) ∈ argmin

A∈C
Jq(A; θ).

这里 C 是固定的候选动作集合。三种信息需求依次是：
机制充分（Mechanism）：表征足以区分会引起不同动力学的物理世界，不论这些差异是否影响任

务；
响应充分（Response）：对于给定 q, C，表征只需保留各候选的代价向量 JCq = (Jq(A; θ))A∈C；
决策充分（Decision）：表征只需足以选出同一个最优候选，或更一般地选出低后悔（Low-Regret）

动作。

机制充分：保留足够物理机制信息，支撑多种动力学查询

响应充分：对当前查询保留候选动作代价

决策充分：保留足以选对动作的信息

可以压缩

继续压缩

具身智能理论学习・2026-11 23

EMBODIED AI / THEORY COLLECTION 021–030

教学自绘：三类充分性对应逐渐更弱的区分要求，不是可实现性定理。

30.3 从代价误差到决策后悔：核心不等式
定义对于候选集的后悔：

Regq(A; θ, C) = Jq(A; θ)−min
A′∈C

Jq(A
′; θ).

假设模型对所有候选的代价具有一致误差界：
sup
A∈C
|Ĵq(A)− Jq(A; θ)| ≤ ϵ.

令 Â = argminA∈C Ĵq(A)，真实最优候选为 A∗。分解：
Jq(Â)− Jq(A

∗) =
[
Jq(Â)− Ĵq(Â)

]
+
[
Ĵq(Â)− Ĵq(A

∗)
]

+
[
Ĵq(A

∗)− Jq(A
∗)
]
.

中间项因 Â 最优而非正，其他两项各不超过 ϵ，因此：

Regq(Â; θ, C) ≤ 2ϵ.

此界说明足够准确地预测所有候选代价，能够保证低后悔选取；但反向命题不成立：很多模型可能把
候选代价整体估错，却依然保持正确的候选排序。如果只需要分出两个候选谁更好，精确重建整个世界的
数值信息可能是不必要的。

30.4 数值例子：精确预测与正确排序不等价
考虑同一个规划时刻的两个候选 A,B，真实代价分别为 J(A) = 10.0、J(B) = 10.3。模型甲预测

(10.1, 10.4)，最大代价误差只有 0.1，也选 A。模型乙预测 (14, 20)，绝对误差很大，但仍选 A，决策后悔
为 0。模型丙预测 (10.3, 10.2)，数值误差虽较小，却选 B，后悔为 0.3。
这个反例解释了为什么仅用视频 MSE 或 latent RMSE 排名世界模型，有时与下游控制性能排序

不一致。决策充分性关心的是任务指定的候选关系，而非所有预测变量的重建误差。

30.5 信息充分性仍依赖候选集及搜索阶段
上面的 2ϵ 界以固定候选集合 C 为前提。真实机器人经常使用 CEM、MPPI 或学习型 proposal 网

络迭代产生候选，世界模型的作用不只是最后挑选，还在于指导前几轮搜索。
在 CEM中，从采样分布 pϕ(A)采集候选，评估代价，保留较优的精英集合，再更新分布参数 ϕ。如

果早期模型只输出 1 bit的“当前最佳候选”，规划器可能不知道第二优、第三优轨迹之间的相对关系，难
以把分布朝更好的动作空间移动。相反，当搜索已经产生一组足够好的候选时，最终决策可能只需要很少
的排序信息。
因此可使用阶段化表达：

早期搜索：较丰富的代价/动态反馈 −→ 后期选择：低带宽排序信息.

这不是普适的压缩算法，而是世界模型表示容量应该随规划阶段分配的研究命题。

具身智能理论学习・2026-11 24

EMBODIED AI / THEORY COLLECTION 021–030

30.6 最新论文一：What Must a World Model Distinguish for Planning?

Wei et al., What Must a World Model Distinguish for Planning?（2026-09-26）提出
Mechanism–Response–Decision 三层充分性与近似决策覆盖分析，在碰撞动力学、双摆、Push-T
和 ManiSkill PushCube 上研究信息率与规划后悔。
证据 A：候选分辨率会改变信息需求。在双摆预测任务，固定 4 s 规划时域和归一化 regret 门槛

0.02，候选数 K = 2, 8, 64 时，所需编码率中位数分别为 0.016, 0.080, 0.782 bits/context。粗决策可以压
缩得很激进，但精密控制要求更细致的动力学信息。
证据 B：早期搜索不能只用最终选择信息。在 Push-T CEM 中，最后候选集中使用 1-bit 决策消

息，仅在最终选择阶段替代完整预测时，代价基本不变（0.180 对 0.179）；但若搜索阶段就只使用 1-bit
消息，即使最终恢复完整预测，平均成本也升至 0.691。同等总信息预算下，把 4-bit 代价消息放在前期、
1-bit 决策消息放在后期，执行成本 0.189；反序分配成本为 0.490，均匀 2-bit 为 0.275。

证据 C：查询引导候选生成，而物理预测保持可复用。在 PushCube的 512个新场景及四种目标方
向中，查询感知 proposal用 8个候选得到 30.83%成功率，查询盲 proposal用 128个候选为 28.19%。
这是 16 倍更少的候选评估，不是端到端墙时 16 倍加速。

Query-aware N=8 Query-blind N=128
0

10

20

30
30.83

28.19

Su
cc
es
s
ra
te
(%
)

根据 Wei et al. (2026) 原论文 Figure 6 数值重绘；不是论文原图。

30.7 WAM、ACWM 和 Modular 的查询位置
该论文区分三个接口。ACWM的 proposal对查询无感，物理预测器只以观测与动作为条件；Joint/WAM

形式让动作生成和结果预测都受查询条件控制；Modular 则让 proposal 接收查询，物理预测器仍保持
动作条件和查询独立。后一形式允许相同动作后果在不同目标下重复评分。
作者发现 Joint 在已见目标上相对 ACWM 的 regret 改善为 0.027，未见目标组合上优势缩小到

0.004；Modular相对 ACWM的未见组合 regret改善为 0.011。这不是对全部WAM架构的普遍判决；
实验仍局限于特定仿真任务、提案数据覆盖和目标组合。

评审式质疑：三类接口也存在训练动作分布覆盖和对任意候选的评估能力差异，因此其优势不能全
部归结为“query conditioning”这单一变量。必须报告候选集质量与选择错误的分解。

30.8 从规划理论到学习闭环：TD-MPC 的结构
潜在世界模型编码 zt = hθ(ot)，用 zt+1 = fθ(zt, at) 与 rt ≈ Rθ(zt, at) 预测未来。有限时域MPPI 候

选评分：

具身智能理论学习・2026-11 25

https://arxiv.org/abs/2609.33030

EMBODIED AI / THEORY COLLECTION 021–030

Ĝ(A) =
H−1∑
h=0

γhRθ(zh, ah) + γHVterm(zH), zh+1 = fθ(zh, ah).

MPPI 用 Actor proposal 和轨迹回报更新候选采样分布，只执行当前优化得到的首个动作，再获
取新观测并滚动规划。该系统天然形成反馈环：Planner 产生轨迹并写入 Replay；Replay 更新世界模
型、Critic、Actor；Critic 和 Actor 再返回 Planner 影响下一批候选。

MPPI Planner Replay Buffer

World Model / CriticActor Policy

执行数据

训练

价值/监督

候选提案
预测与终端价值

教学自绘的 TD-MPC 规划–学习闭环，非 PL-MPC 原始 Figure 2。

30.9 最新论文二：PL-MPC 如何修正闭环三个接口？
Boyalakuntla et al., Beyond Policy Alignment: Closing the Planning–Learning Loop

（2026-09-30）在 policy-constrained TD-MPC 基础上，保持世界模型架构及 MPPI 优化器不变，
分别修改 Critic 监督、规划器终端值、Planner–Actor 蒸馏。

30.9.1 MTD：多步奖励更快进入 Critic

一阶 TD 目标只使用当前观测奖励：

y
(1)
t = rt + γQrmθ̄ (zt+1, πθ(zt+1)).

PL-MPC 在可得的 replay 区间使用实际执行奖励，超出采样区间才以模型生成尾部奖励：

y
(n)
t =

n−1∑
k=0

γkr̃t+k + γnQrmθ̄ (zendt,n , πθ(z
end
t,n )).

这里 r̃ 的“真实前缀 + 模型尾部”必须分清；默认 n = H = 3，不同 replay slice 位置含有不同长度的
实际奖励前缀，不能把该目标误称为完全观测的 n 步返回。

30.9.2 ATE：在规划终点惩罚 Critic 分歧

定义目标 Critic 集成在终点的标准差：

uH = Stdi=1,...,M Q
(i)

θ̄
(zH , πθ(zH)),

并构造：

V ATEterm(zH) = Qraθ (zH , πθ(zH))− η(uH)uH .

η(uH)用最近的 ensemble分歧统计自适应缩放。ATE改变规划阶段的终端打分，不直接改变MTD
的 TD 目标；分歧是风险代理，并非严格校准的预测错误概率。

具身智能理论学习・2026-11 26

https://arxiv.org/abs/2609.39751

EMBODIED AI / THEORY COLLECTION 021–030

30.9.3 RAD：按已实现回报蒸馏 Planner 行为

对每条 planner-executed episode τ 计算实现的总回报 G(τ)，以近期样本回报中位数与标准差归
一化：

w(τ) = clip
[
exp G(τ)−Gmed

max(Gstd, ϵ)
, 0, wmax

]
.

Actor 增加监督：

Ldistill = λDED

[
1

H

H−1∑
t=0

w(τ)(− logπθ(at|zt))
]
.

这样从 Planner 学习时会更重视真实高回报 episode，但过早蒸馏也可能将差的早期 Planner 行为固
化，所以需研究 Warmup 与长期训练动态。

30.10 PL-MPC 的实验、方差与适用范围
作者在HumanoidBench的 balance-hard上，TD-M(PC)2的 Total Average Return为 98±18，

PL-MPC 为 387± 255；hurdle 从 199± 13 到 466± 200，但跨种子方差很大，且在若干其他任务上并
非均优于基线。作者在 KUKA IIWA14 扳手–螺母对齐中使用全仿真训练和零样本真机部署；训练尺寸
真机成功率为 74.2%（31 次）对比 61.3%（31 次），置信区间重叠，说明结果具有积极方向但不能轻率
断言统计显著。新尺寸也有成功趋势，样本量更小。

30.11 对长时序 WAM / VLA 的研究框架
第一，先从下游动作选择需求定义世界模型表征，而非单纯追求视觉重建。第二，区分“提案搜到好

动作”和“模型对好动作排序准确”：候选集 regret 与选择 regret 应分解汇报。第三，Actor、Critic、
世界模型与执行器构成闭环，必须测量模型偏差如何经过 Planner 反馈到训练数据分布。第四，若使用
冻结 VLA与世界模型验证器，应同时考虑真实执行动作、CBF过滤、任务级记忆和不确定性门控，不要
把世界预测准确直接当作任务收益。

30.12 一组可复现的科研实验
在 Push-T 或 LIBERO 接触任务中，固定 N 个候选、CEM/MPPI 迭代次数和每个模型计算预算，

分别训练：(A) 像素重建世界模型；(B) latent transition world model；(C) 候选代价回归表征；(D)
决策排序监督；(E) Query-aware Proposal + Query-blind Predictor。统一记录测试候选集、动作
结果、世界模型预测误差、候选集 regret、选择 regret、真实执行成功率和 GPU 延迟。
再固定 Actor/Critic结构，单独加入MTD、ATE、RAD及其组合，报告每种模块在不同种子、不同

任务和不同在线交互预算下的表现。对于“动作块异常要不要提前终止”，必须用相同检查点的 Continue
与 Replan 反事实比较，确认干预价值，而不是只依赖 ∥ẑ − z∥。

不要误用充分性理论：固定候选集下能选择最优动作的低维码，未必能支持迭代搜索发现候选；模
拟器中的 regret 界，也不自动约束现实机器人在接触、相机漂移与域外动力学下的实际任务风险。

30.13 课后思考
题目一（理论）：假设所有候选的世界模型代价误差均不超过 0.07。证明预测最优动作的真实 regret 至
多为 0.14。构造一个绝对预测误差很大但决策 regret 为 0 的反例。
题目二（实验）：在 WAM + MPPI 中设计双因素实验：Query 对 Proposal 的条件作用与 Query 对

具身智能理论学习・2026-11 27

EMBODIED AI / THEORY COLLECTION 021–030

Predictor 的条件作用。如何同时控制候选训练分布与计算预算，避免把改善错误归因于某一个条件模
块？

参考文献与作者原图入口
Wei et al., What Must a World Model Distinguish for Planning?, 2026-09-26；原始 Fig-

ure 4/6/7/8；Boyalakuntla et al., PL-MPC, 2026-09-30；PL-MPC 原始 Figure 2 与实验 Table；
Hansen et al., TD-MPC2。

本 讲 一 句 话 总 结： 世 界 模 型 的 有 效 性 由 查 询、 候 选 集 和 规 划 阶 段 决 定；Mecha-
nism/Response/Decision 充分性揭示了压缩边界，而规划–学习闭环要求 Critic 监督、候
选搜索和 Actor 蒸馏共同可靠。

具身智能理论学习・2026-11 28

https://arxiv.org/html/2609.33030v1
https://arxiv.org/html/2609.33030v1
https://arxiv.org/html/2609.33030v1
https://arxiv.org/html/2609.39751v1
https://arxiv.org/html/2609.39751v1
https://arxiv.org/abs/2310.16828
