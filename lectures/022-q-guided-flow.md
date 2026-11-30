# 第022讲｜Q-Guided Flow：价值梯度如何训练动作生成

> 历史合订本转录拆分版，来源：[021-030-pdf-transcription.md](../archive/021-030-pdf-transcription.md)。保留现存可提取正文，不是原聊天逐字记录；图表及部分公式可能缺失，未重新核实历史论文信息。

EMBODIED AI / LECTURE 022

第 022 讲 Q-Guided Flow：价值梯度如何训练动作
生成
关键词：Flow Matching / Critic 梯度 / 近终点局部监督

22.1 从行为克隆到价值引导
标准线性 Flow Matching 从随机变量 ϵ ∼ N (0, I) 生成动作块 A ∈ RH×da：

xτ = (1− τ)ϵ+ τA, uτ = A− ϵ,

LFM = E∥vθ(xτ , τ, c)− (A− ϵ)∥22.

τ 是生成时间，而非物理控制时间。模仿目标逼近示教动作分布，但不会自动提高任务回报。经典 Actor-
Critic 则希望提高 Q(s,A)；若直接把 Q 的梯度反传穿过 10 次或更多 Flow ODE 积分，会增加内存、
时间和数值敏感性。

22.2 从 KL 行为约束推导目标策略
考虑在保持参考策略附近最大化价值：

max
π

EA∼πQ(s,A)− αDKL(π∥πref).

对分布作变分优化，增加归一化拉格朗日项，得到指数倾斜分布：

π∗(A|s) = πref(A|s)
Z(s)

exp
(
Q(s,A)

α

)
∇A logπ∗ = ∇A logπref + α−1∇AQ.

该公式刻画理想目标动作分布，并不是 VLA Flow 网络的直接参数更新公式。仍需要把 ∇AQ 转换
为速度场训练信号。

22.3 控制论视角：Flow 的局部修正
以预训练速度场 vref 为名义流，施加修正 ∆v：

ẋτ = vref(xτ , τ) + ∆v(xτ , τ).

最大化终端 Q 且惩罚修正能量：

V (x, τ) = sup
∆v

[
Q(s, x1)−

ρ

2

∫ 1

τ

∥∆v∥2du
]
.

HJB 方程对控制修正求极值得 ∆v∗ = ρ−1∇xV (x, τ)。接近生成终点时，在局部光滑假设下可由一次欧拉
外推估计干净动作：

x̂ref1 = xτ + (1− τ)vref(xτ , τ).

近终点使用 ∇AQ(s, x̂ref1 ) 近似 HJB 梯度的主要项；误差随剩余生成时间缩短而趋于减小，但不应在早期
噪声状态无条件使用。

具身智能理论学习・2026-11 3

EMBODIED AI / THEORY COLLECTION 021–030

22.4 Q-VGM 速度监督及数值例子
对参考动作执行少量归一化 Q 梯度上升：

Âj+1 = Âj + η
∇AQ(s, Âj)

∥∇AQ(s, Âj)∥+ ϵ
.

只接受 Critic 预测价值更好的候选（Keep-Best），将动作位移换算为速度修正目标：

∆̂vQ =
AQ − x̂ref1

1− τ

Lalign =
∑
k∈K

∥(vθ − vref)− sg(∆̂vQ)∥2.

若 Q(a) = 1− (a− 0.8)2，参考动作为 0.2，归一化上升步长 0.05，得到新动作 0.25，价值从 0.64 提
高到 0.6975；在 τ = 0.8，局部速度修正为 0.05/0.2 = 0.25。接近 τ = 1 时分母变小，需要步幅限制、动
作尺度和梯度裁剪。

22.5 离线到在线：Critic 目标的区别
动作块奖励按 RH =

∑H−1
i=0 γirt+i 计算。离线阶段使用 IQL 风格：

yoff = RH + γH(1− d)VIQL(s
′),

从数据支持的状态价值回归，而不是盲目查询数据外下一动作。在线阶段可用双目标 Critic 的保守 TD：

yon = RH + γH(1− d)min
i

Qϕ̄i(s
′, A′), A′ ∼ πθ.

这里 H 是实际执行长度；如果动作块提前截断，必须改用真实前缀长度及对应奖励，不能照抄固定 H。

22.6 近期论文及证据
Q-VGM: Q-Guided Value-Gradient Matching（2026-09-17的 v5）将 Q引导蒸馏到动作生成

器；在 LIBERO四套件上，离线平均成功率从 few-shot SFT的 84.6%提高到 90.7%，在线得到 98.4%，
对照 PPO 为 97.4%。真机双臂三任务共 59/60 成功，对照为 40/60；样本量与场景分布限制了普遍性。
VGFM 则通过中间动作预测直接施加价值目标，机制与 Q-VGM 不同。

Critic 梯度在 OOD 动作上可能被策略利用：预测 Q 上升不等于真实回报上升。应测量梯度步幅与
真实回报的相关性、动作约束违反、模型推理延迟与训练 GPU 成本。

22.7 实验与结论
保持相同 VLA checkpoint、Critic网络、rollout数据、归一化、控制预算，比较仅 SFT、Best-of-N、

测试时 Q 引导和训练期 Q-VGM；对每个候选的 ∆Q 与真实回报 ∆R 做配对评估，额外检查是否触碰
IK 与安全约束。将每条实验的交互环境步与 GPU 时间分别报告，避免把样本效率误写为端到端加速。

22.8 课后思考
题目一（理论）：为什么在 τ = 0.99 处同样 0.05 的动作改变量会产生比 τ = 0.8 更大的速度目标？

具身智能理论学习・2026-11 4

https://arxiv.org/abs/2606.08015
https://arxiv.org/abs/2609.14261

EMBODIED AI / THEORY COLLECTION 021–030

题目二（实验）：如何构造 Critic Exploitation 诊断，区分高估值、动作物理不可行与 Flow 训练不稳
定？

参考与原图
Lipman et al., Flow Matching；IQL；Q-VGM v5 图表。

本讲一句话总结：Q-Guided Flow 不等于直接把梯度穿过整条生成链，而是将可靠的局部 Q 改进
转换成 Flow 速度监督，关键受 Critic 可信度与分布约束限制。

具身智能理论学习・2026-11 5

https://arxiv.org/abs/2210.02747
https://arxiv.org/abs/2110.06169
https://arxiv.org/html/2606.08015v5

EMBODIED AI / THEORY COLLECTION 021–030
