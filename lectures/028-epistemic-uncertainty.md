# 第028讲｜VLA 认知不确定性与主动数据采集

> 历史合订本转录拆分版，来源：[021-030-pdf-transcription.md](../archive/021-030-pdf-transcription.md)。保留现存可提取正文，不是原聊天逐字记录；图表及部分公式可能缺失，未重新核实历史论文信息。

EMBODIED AI / LECTURE 028

第 028 讲 VLA 认知不确定性与主动数据采集
关键词：Epistemic Uncertainty / Gaussian Process / Human Referral

28.1 为什么动作多模态不等于“不知道”？
固定 Flow Matching VLA 即使面对熟悉物体，也可能从不同随机噪声生成两条均可成功的接近轨

迹，这属于动作的固有多模态性。模型对陌生材质、陌生视角或新语言缺乏训练经验，则属于认知不确定
性。两者分别可联系于 Aleatoric 和 Epistemic，不应仅凭生成动作方差混为一谈。

28.2 总方差分解与贝叶斯直觉
若把参数视为后验随机变量 θ ∼ p(θ|D)，则

p(a|o,D) =
∫

p(a|o, θ)p(θ|D) dθ.

利用总方差公式：

Var(A|o,D) = Eθ|D Var(A|o, θ)
+ Varθ|D E[A|o, θ].

第一项描述模型给定时的动作不确定性，第二项描述模型参数的不确定性。大规模 VLA 完整贝叶斯
后验通常不可得，Deep Ensemble通过不同模型预测分歧近似第二项，但同时训练与执行多个 VLA的
代价很高。

28.3 冻结 VLA + 高斯过程核方差
从原 VLA 的视觉–语言骨干抽取特征 z = ϕθ(o, l, s)，对已有示教构造支持集 Z = (z1, . . . , zN )。选择

RBF 核：
k(z, z′) = σ2

f exp[−∥z − z′∥2/(2ℓ2)].

设 Kij = k(zi, zj)，k∗ = (k(zi, z∗))
N
i=1。把辅助未知函数设为零均值 GP、核为 k，带噪声/岭正则 λ > 0，

联合高斯条件分布给出：

UKV(z∗) = k(z∗, z∗)− k⊤
∗ (K + λI)−1k∗.

这是特征空间覆盖程度的代理分数，不需要回归失败标签，也不是整个 VLA 参数的精确后验方差。
用 Cholesky K + λI = LL⊤ 与三角方程 Lv = k∗ 计算 U = k(z∗, z∗) − ∥v∥2，避免显式求逆；精确 GP
预处理约需 O(N3)，大数据集需诱导点等近似。

具身智能理论学习・2026-11 18

EMBODIED AI / THEORY COLLECTION 021–030

28.4 可计算的单支持点案例
支持点只有 z = 0，RBF 核幅值与长度尺度均为 1、λ = 0.01，则：

U(x) = 1− e−x
2

1.01
.

训练点处约为 0.0099，距离一个尺度时为 0.6358，距离两个尺度时为 0.9819。在 GP 假设下支持点越接
近，条件方差越低；但潜空间距离若因池化或标准化错误而与控制语义不一致，该分数就可能给出误导性
结论。

28.5 不确定性用于主动示教与求助
主动数据采集可从候选状态中优先选择 U(z) 高的状态请求示教，但高不确定性并不意味着该示教具

有最高边际价值。若存在 Primary 与 Supervisor 两策略，从条件 i 转交 Supervisor 的真实增益为
gi = si− pi，其中 si, pi 分别为两者成功概率。固定 q 的求助预算时，最理想的是优先选 gi 大的情况，而
不是仅仅选陌生的样本。高 U 可能与求助收益相关，也可能因为 Supervisor 同样失败而无益。

28.6 近期论文：Post-hoc Epistemic Uncertainty

Post-hoc Epistemic Uncertainty for Vision-Language-Action Policies（2026-10-21）使用
冻结 SmolVLA 的 Context 特征和 Action Expert 隐状态构建 KV-Ctx / KV-Dec。LIBERO-10 主
动示教最终成功率中，随机采集 54.7%、KV-Ctx 65.7%、双模型 GU 64.4%。KV-Ctx 候选评分额外开
销每轮约 1 GPU 分钟，GU 为 44.6 GPU 分钟；但不同方法得到的唯一示教数也不同，不能把差异完
全解释为选择质量。在任务内扰动和 Supervisor 求助实验中，KV-Dec 的 Failure AUROC 为 0.79，
Within-task Referral nAUC 为 0.46；后者不是 46% 成功率。论文强调跨任务覆盖程度识别不等于单
次执行失败预测。

28.7 科研评价与实验设计
在相同 VLA checkpoint、候选数量和数据预算下比较动作采样方差、kNN 距离、Mahalanobis、

KV-Ctx、KV-Dec 和双 VLA 分歧。做三类分离的测试：(1) 训练任务数据稀疏度；(2) 同任务内视觉/语
言/接触扰动；(3) 固定求助预算的实际任务收益。按 episode 拆分支持、校准、测试集，避免相邻帧泄
漏。若世界模型用于动作验证，应把 GP 训练经验覆盖、世界预测误差和 CBF 物理安全作为三类不同观
测，不能把 GP 方差 0.8 解释成 80% 失败率。

28.8 课后思考
题目一（理论）：从二维联合高斯条件分布推导核条件方差，说明它为何不需要 yZ 回归标签。
题目二（实验）：设计一个在熟悉外观下改变摩擦系数、而 GP 方差可能仍低的实验，并解释如何避免不
确定性指标的虚假安全感。

参考与原图
Rasmussen and Williams, GPML；Deep Ensembles；Keller et al. 的 Figure 1、2。

本讲一句话总结：核方差可低成本估计冻结 VLA的潜空间经验覆盖，但它不是执行失败概率或物理
安全保证；是否值得求助，必须评估求助后的实际增益。

具身智能理论学习・2026-11 19

https://arxiv.org/abs/2610.29730
https://gaussianprocess.org/gpml/
https://arxiv.org/abs/1612.01474
https://arxiv.org/html/2610.29730v1

EMBODIED AI / THEORY COLLECTION 021–030
