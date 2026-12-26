# 第071讲｜Critic 加权模仿：机器人纠错数据不是越多越好

2026-12-26 · 具身智能理论课程 · 难度 ★★★★☆  
前置：第005讲 BC/DAgger、第008讲 Advantage、第026讲残差 RL、第070讲 GRPO 冷启动。本讲是12月26日手动补发，按已归档编号续接；不补造12月24、25日的历史正文。

## 1. 工程问题：老师的每次纠错都值得照抄吗？

想象机械臂将插头插入插座：VLA 已能将插头送到入口附近，但最后几毫米对准失败。教师（人工遥操作或视觉推理 Agent）介入：有时横移 1 mm 就能恢复，有时判断错误，反而造成偏移。若把所有干预动作一律当作正确标签进行 BC，学生可能模仿到低质量动作。

本讲解决的是 **纠错数据如何定权**，而非再次学习 DAgger 的数据采集机制。已有可靠 Critic、同一状态下可评价教师与学生动作，而且纠错数据质量不均时，值得尝试；没有可信 Critic 时，先用固定权重 BC 和人工质检。

| 阶段 | 输入 | 输出 |
|---|---|---|
| 常规操作 | 图像、语言、关节状态 | 原 VLA 动作块 |
| 精细操作 | 当前观测、学生提案 | 局部策略动作块 |
| 训练期纠错 | 学生失败风险、教师反馈 | 实际执行动作及来源标签 |
| 后训练 | replay、目标 Critic | 加权 BC 更新 |
| 部署 | VLA、局部策略及路由 | 无教师自主操作 |

## 2. 热点事件：PARIS（2026-12-21）

Chen、Wu、Wang 等人的 [PARIS 预印本](https://arxiv.org/abs/2612.34830) 在精密操作阶段让局部 RLT 策略按需请求多模态教师，其纠错经验用于更新学生；部署不再调用教师。原文 Fig. 1、Fig. 2 展示架构，[正文及原图](https://arxiv.org/html/2612.34830v1)。本讲关注论文第3.4节的纠错权重机制。

| 作者报告的最终测试 | 成功率 |
|---|---:|
| 任务微调 VLA | 73.2% |
| GSBR，无教师纠错 | 76.8% |
| 完整 PARIS | 98.8%（247/250） |

五项测试包括四类真机任务和一项仿真插孔。完整方案相对无纠错 GSBR 高22.0个百分点，但包含多个组件，不能全归因于加权 BC。更针对性的 Table 2 消融如下（均使用 GSBR）：

| 方法 | 线束装配（真机） | 插孔（仿真） |
|---|---:|---:|
| 固定 BC 权重 | 46/50 | 47/50 |
| Critic 加权 BC | 49/50 | 50/50 |
| 提升 | +6 pp | +6 pp |

两组独立采集在线经验，初始权重、warmup 轨迹相同；每个方案每项任务仅评估一个最终 checkpoint。不能由这组数据推断多随机种子显著性。作者表示代码拟在接收后发布，当前不声称已有可复现完整代码。

**热点→理论→科研启示：** 当教师有误判，不能只看干预次数；要检验同状态下纠错动作与学生提案的价值差，并用有界权重降低 Critic 误差放大的风险。

## 3. 学术谱系

- Stéphane Ross、Geoffrey J. Gordon、J. Andrew Bagnell 共同署名 DAgger（AISTATS 2011）：采集学习者自身状态上的专家标签，缓解协变量偏移。
- Xue Bin Peng、Aviral Kumar、Grace Zhang、Sergey Levine 共同署名 AWR（2019）：把优势加权转化为监督回归式策略优化。
- Tongqing Chen、Hang Wu、Jiasen Wang 等共同署名 PARIS（2026）：把 Critic 加权用于实际执行的 Agent 纠错，并保留自主动作支持约束。

上述仅为公开共同作者关系和方法演进，不把理论传承推断为直接师承。参考 [DAgger](https://proceedings.mlr.press/v15/ross11a.html)、[AWR](https://arxiv.org/abs/1910.00177)、[PARIS](https://arxiv.org/abs/2612.34830)。

## 4. 数学推导及工程含义

### 4.1 为什么 BC 会受错误纠错影响？

设状态 $s$ 为腕部相机、关节状态及任务上下文；教师实际执行动作块 $a^T\in\mathbb R^{H\times D}$，学生输出 $\pi_\theta(s)$。教学版 BC 损失为：

$$
L_{\mathrm{BC}}=\frac{1}{HD}\|\pi_\theta(s)-a^T\|_F^2.
$$

设单维学生输出 $x$，固定状态下反复出现两个教师标签 $y_1,y_2$。加权平方误差 $w_1(x-y_1)^2+w_2(x-y_2)^2$ 对 $x$ 求导并令其为零：

$$
x^*=\frac{w_1y_1+w_2y_2}{w_1+w_2}.
$$

当正确纠错是 +1 mm、错误纠错是 -1 mm 且权重相同，最优输出是 0 mm（不移动）。这揭示了矛盾监督的工程后果。对多模态动作，这只是单模态回归例子，并不是要求所有生成策略都输出平均值。

### 4.2 用同一状态的价值差计算权重

令 $\bar Q^-(s,a)$ 为冻结目标 Critic 多头均值。对齐同一时刻、同一动作长度和归一化空间：

$$
\Delta Q=\bar Q^-(s,a^T)-\bar Q^-(s,\pi_\theta(s)).
$$

$Q$ 表示期望折扣回报（奖励单位），不直接等于成功概率。若教师动作较好，$\Delta Q>0$。PARIS 使用如下有界调制（原文 Eq. 3）：

$$
w=\operatorname{stopgrad}\left(0.5+
\frac{1}{1+\exp(-\Delta Q/\tau)}\right),
\qquad \tau=0.1 .
$$

$0.5<w<1.5$；零优势时 $w=1$。与指数优势加权相比，它不会让少数极大价值估计无限放大。其作用是软调制，不是安全认证，也不是 AWR 的原始目标。

教学版损失简化为

$$
L=\frac{\sum_i w_i m_i \ell_i}{\sum_i m_i},
\quad \ell_i=\frac{\|\pi_\theta(s_i)-a_i^T\|_F^2}{HD}.
$$

$m_i$ 指有效教师窗口；若无有效窗口则跳过该项。对权重停止梯度后，$\nabla_\theta L$ 仅通过模仿损失进入策略，避免策略通过改变价值差来减小权重。真实论文还包含 RL、动作差分监督、独立的自主动作支持约束；上式不是论文完整目标。

### 4.3 数值算例：横移纠错

| Q(教师) | Q(学生) | 差值 | 权重（温度0.1） |
|---:|---:|---:|---:|
| 0.85 | 0.55 | 0.30 | 1.453 |
| 0.55 | 0.55 | 0 | 1.000 |
| 0.25 | 0.55 | -0.30 | 0.547 |

正确 +1 mm、错误 -1 mm，代入后得到 $x^*=0.453$ mm（固定权重为0 mm）。仍未达到最优 +1 mm，说明有界权重是抗噪调制，不是自动剔除错误标签。上述为教学算例，非真机结果。

## 5. 如何改进自己的训练代码？

先记录实际执行的动作，而非最初计划。每个窗口包含时间戳、观测、动作、控制来源、有效长度及终止信息。归一化动作后输入 Critic，动作形状 [B,H,D]；Q 值形状 [B] 或 [B,K]（K 个头）。PARIS 对纯 Agent 来源、完整窗口评分，混合来源、填充窗口及 warmup 保持权重1；不可误标人工示教。训练、评估均要按 episode 划分，避免泄漏。

```python
# 教学版 PyTorch 核心：输入 pred, teacher [B,H,D]
# eligible [B] 为完整纯教师窗口，valid [B,H] 有效教师槽
with torch.no_grad():
    qt = target_critic(obs, teacher).mean(dim=-1)
    qs = target_critic(obs, pred.detach()).mean(dim=-1)
    w = 0.5 + torch.sigmoid((qt - qs) / 0.1)
    w = torch.where(eligible, w, torch.ones_like(w))
per_step = (pred - teacher).square().mean(dim=-1)
loss_bc = (per_step * valid * w[:, None]).sum()
loss_bc = loss_bc / valid.sum().clamp_min(1)
```

此伪代码假定 Critic 输出 [B,K]、valid 是布尔或0/1掩码；Critic 需另用真实转移训练。混合窗口只对教师槽应用 BC，不能把自主槽当教师标签。

## 6. 最小可复现实验（CPU，约数秒）

先不要训练整个 VLA，更不直接上真机。使用 NumPy 生成教学合成纠错数据，在同一个有噪声标签集合中模拟固定、准确 Critic 加权和错误 Critic 加权的最优常量回归。无需下载数据或 GPU；运行下方代码（Python 3、NumPy）。此实验验证数学机制，不验证 PARIS 真机效果。

```python
import numpy as np
rng = np.random.default_rng(71)
N = 10000
good = rng.random(N) < 0.5
a = np.where(good, 1., -1.)       # mm
delta = np.where(good, .3, -.3)   # reward units
for name, d in [("fixed", delta*0),
                ("correct", delta),
                ("inverted", -delta)]:
    w = .5 + 1/(1 + np.exp(-d/.1))
    pred = np.sum(w*a)/np.sum(w)
    print(name, round(pred, 4), round(abs(pred-1), 4))
```

| 对照 | 预期结果（约） | 解释 |
|---|---:|---|
| 固定 BC | 0 mm | 标签冲突 |
| 可靠 Critic | +0.45 mm | 接近正确方向 |
| 反向 Critic | -0.45 mm | 错误评价可把策略推向反方向 |

实际运行结果（seed=71，10000个合成样本）：固定 BC -0.0086 mm（绝对误差1.0086 mm），可靠 Critic +0.4457 mm（误差0.5543 mm），反向 Critic -0.4594 mm（误差1.4594 mm）。这只是合成回归，不是机器人实测。

第二阶段：用 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 的开源仿真环境自行生成插孔或选择近似精细操作任务，保存配对教师/学生候选与后续结果。在所有组固定初始权重、状态采样、动作范围和训练更新数，比较固定 BC、有界加权、人工质量过滤；至少3个种子，使用未见初态、教师完全关闭的评估。报告任务成功率、干预耗时、单位成功训练时间、Critic 排序正确率。先从离线日志/仿真验证；若有界加权不稳定或验证集排序不优于随机，则停用它，回到固定 BC 并校验奖励、动作对齐和 Q 分布。真机只能在适当限速、工作空间和独立安全保护下验证。

## 7. 实践收益与成本

- 已发表证据：论文两项消融各 +6 个百分点，不能推广到所有机器人。
- 工程成本：若已有目标 Critic，每个合格窗口需两次 Q 前向评估（可合批）；记录 GPU 时间、显存与训练吞吐，不预设实测收益。
- 若教师动作几乎都可靠、没有 Critic 或样本很少，固定 BC/人工质量过滤更简单。Critic 在分布外容易外推，要检验排序可靠性并监测权重饱和情况。
- 动作分量单位需统一：平移 m 或 mm、旋转 rad、夹爪开合量；归一化只在相同训练/推理约定下有效。不要把预测 Q 当作碰撞概率。

## 8. 今天可以直接做什么？

在现有训练的 replay 中抽取100个完整纠错窗口，保存同状态教师与学生两组动作及 Q 值。绘制价值差和权重分布，核查前10、后10个窗口真实执行结果；先做离线审计，再决定是否修改 loss。

课后题：若正确标签权重1.2、错误标签权重0.8，各占一半，回归输出是多少？答：0.2 mm。若 Critic 全部预测相等，加权 BC 退化为什么？答：固定权重 BC。

## 参考文献

1. Chen et al., PARIS, 2026-12-21, [arXiv:2612.34830](https://arxiv.org/html/2612.34830v1)，Eq. 3, Table 1–3, Fig. 1–2。
2. Ross, Gordon & Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011. [PMLR](https://proceedings.mlr.press/v15/ross11a.html).
3. Peng et al. Advantage-Weighted Regression, 2019. [arXiv:1910.00177](https://arxiv.org/abs/1910.00177).
4. [LIBERO 开源项目](https://github.com/Lifelong-Robot-Learning/LIBERO)。

进度：第071讲。下一讲继续独立主题。本期为公开教学算例，不涉及任何未公开项目。

