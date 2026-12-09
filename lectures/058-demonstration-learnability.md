# 第058讲｜示教可学习性：条件方差与观测混叠诊断

2026-12-10 · 模仿学习 / 数据工程 / VLA 训练

**难度：★★★★☆。前置：条件概率、最小二乘、BC（005）、POMDP（001）。**

## 1. 实际瓶颈与今天的收益

示教成功率很高、训练损失也下降，部署时却在抓取前停顿或左右犹豫？先不要增加训练步数。检查学生策略实际能看到的观测是否足以解释老师的动作。今天学习一个低成本诊断：条件动作方差。它可在离线日志上运行，不需要重训 VLA，也不需要机器人。它不能单独预测成功率，但能定位值得回看视频、补传感器或统一示教规范的片段。

## 2. 热点事件 → 理论机制 → 科研启示

2026-12-03，UC Berkeley 与 NVIDIA 的 Zhu 等发布 [Agentic Data Curation](https://arxiv.org/html/2612.06252v1)。编码 Agent 修改具有仿真特权信息的教师程序、采集数据和训练配方，再依据学生 rollout 的失败位置迭代。作者区分观测不足、策略不一致与恢复能力不足三类缺陷。教师成功不是学生可学习性的充分条件。科研启示：把示教生成器作为可优化模块，先做可控的数据干预，再评估策略，而非盲目扩大模型。该结果为预印本作者报告，非独立复现。

[作者原始 Figure 7：数据缺陷与修复](https://arxiv.org/html/2612.06252v1/fig6_v27.png)（CC BY 4.0，Zhu 等）。

## 3. 学术谱系

2019 年，Pim de Haan、Dinesh Jayaraman、Sergey Levine 共同发表 NeurIPS 的 Causal Confusion in Imitation Learning，指出模仿策略可能依赖部署时失效的相关性；这是因果混淆，与本讲观测不足造成的动作歧义不同。2021 年，Ajay Mandlekar 与 Yuke Zhu 等共同开展 robomimic 的离线示教研究，建立数据质量与策略评测框架。Yuke Zhu 亦参与 2026 年上述论文，形成可核实的研究合作联系。以上五人为共同作者关系，不推断导师身份。来源：[NeurIPS](https://papers.neurips.cc/paper_files/paper/2019/hash/947018640bf36a2bb609d3557a285329-Abstract.html)、[robomimic](https://robomimic.github.io/)、[2026 论文](https://arxiv.org/abs/2612.06252)。

## 4. 数学推导：为什么增加数据无法解决所有问题？

令 $S$ 为真实状态，$O$ 为部署可用的观测，$A$ 为教师动作。教师可能根据物体真实位姿、接触标志或内部阶段决策，而学生只能使用 $O$。考虑确定性平方损失 BC：

$$
R(f)=\mathbb E\|A-f(O)\|_2^2.
$$

令 $\mu(O)=\mathbb E[A\mid O]$。将误差拆成 $A-\mu(O)$ 与 $\mu(O)-f(O)$，交叉项在给定 $O$ 时为零，故

$$
R(f)=\mathbb E\,\mathrm{tr}\,\mathrm{Cov}(A\mid O)+\mathbb E\|\mu(O)-f(O)\|^2.
$$

最优确定性预测是条件均值；第一项为该观测与平方损失下不可约的误差，第二项包含模型近似、估计与优化不足。更多相同分布的数据只能帮助接近最优预测，不能消除第一项。

若加入部署可获得的历史或传感器 $H$，全协方差公式给出：

$$
\begin{aligned}
&\mathbb E\,\mathrm{tr}\,\mathrm{Cov}(A\mid O)\\
&-\mathbb E\,\mathrm{tr}\,\mathrm{Cov}(A\mid O,H)\\
&=\mathbb E\|\mathbb E[A\mid O,H]-\mathbb E[A\mid O]\|^2\geq0.
\end{aligned}
$$

这是理想 Bayes 风险差，不保证有限数据模型或闭环成功率改善。对生成式 VLA，扩散/流模型能表达多峰分布，不必输出均值；但如果不同动作对应不可观察的不同真实状态，表达多峰仍不能知道此刻应选哪一峰。反之，若两种动作都安全有效，多峰本身并不是坏数据。

## 5. 数值算例：视觉相同但动作不同

简化一维避障：同一观测下，隐藏状态决定应向左或右移动 0.02 m，二者等概率；动作方向选错则失败，均值动作停在原地也失败（教学设定）。

| 输入 | 最优平方损失预测 | 每维 MSE | 决策结果 |
|---|---|---:|---|
| 仅当前观测 | 0 mm | 400 mm² | 停顿 |
| 当前观测 + 可辨识状态 | ±20 mm | 0 mm² | 选择正确方向 |

在隐藏状态完全不可辨识的条件下，随机选择方向的理论成功率也只有 50%。这不是对真实机器人成功率的预测。若两条路线实际都可行，应考虑保留多模态，而非强制删除其中一条。

## 6. 工程接口与离线诊断

| 变量 | 实现 | 单位/形状 |
|---|---|---|
| O | 当前 RGB 特征、关节编码器、语言 | N×D，标准化 |
| H | 历史帧、夹爪状态、可用触觉 | N×D_h |
| A | 实际执行的动作，不是下一帧状态 | N×K，m/rad 或归一化 |
| E | episode ID，分组切分 | N |
| score | 邻居动作平方距离均值 | 标准化动作² |

对每个查询帧，只检索其他训练 episode 的近邻。同任务、同本体、同控制周期、同阶段语义下比较。输入使用训练集统计量标准化；动作使用训练集尺度或物理容差分维归一化。定义诊断分数：

$$
D_i=\frac1{k}\sum_{j\in\mathcal N_k(i)}\|\bar a_i-\bar a_j\|^2.
$$

若邻域足够小且样本近似独立同分布，两个条件动作的平方差期望约为条件方差迹的两倍。有限近邻下还混有状态变化、传感器误差、时间错位等；因此它是诊断代理而非无偏估计。必须同时报告近邻距离，禁止把远距离匹配当作混叠。

控制闭环：采集同步日志 → 按 episode 划分 → 近邻检索与异常片段回看 → 修复观测或示教规则 → 固定策略骨干重训 → 独立仿真 rollout → 受控真机验证。所有真机动作仍经过独立限位、速度、力与急停检查。

## 7. 最小可复现实验（MVP）

环境：Python 3.10+、NumPy、scikit-learn。命令：`pip install numpy scikit-learn`。下面的合成数据不依赖 GPU；程序可保存为 `audit.py` 后运行 `python audit.py`。用 40 个 episode、每个 20 帧模拟隐藏分支；前 30 个训练，后 10 个评估。分支可作为教学中的可用传感器替代，不代表真实数据天然存在此变量。

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

rng = np.random.default_rng(7)
ep = np.repeat(np.arange(40), 20)
x = rng.uniform(-1, 1, (800, 1))
h = rng.choice([-1., 1.], (800, 1))
a = 0.02 * h  # metres
tr, te = ep < 30, ep >= 30

def audit(obs):
    scaler = StandardScaler().fit(obs[tr])
    z = scaler.transform(obs)
    knn = NearestNeighbors(n_neighbors=10).fit(z[tr])
    dist, idx = knn.kneighbors(z[te])
    neighbors = a[tr][idx]  # [200, 10, 1]
    pair = ((a[te, None] - neighbors) / 0.02)**2
    mse = ((a[te] - neighbors.mean(axis=1))**2).mean()
    print(round(pair.mean(), 4), round(mse*1e6, 2),
          round(np.median(dist), 4))

for obs in [x, np.c_[x, h]]:
    audit(obs)
```

输出三列为无量纲平均动作差、近邻均值预测 MSE（mm²）、标准化空间的近邻距离中位数。期望第二组动作差和 MSE 为零或明显下降；实际脚本在本期制作时已执行，输出见正文末的实验记录。

真实数据入口：[robomimic 数据集](https://huggingface.co/datasets/robomimic/robomimic_datasets)、[下载与版本说明](https://github.com/ARISE-Initiative/robomimic/blob/master/docs/datasets/robomimic_v0.1.md)。选 Square low_dim，读取 HDF5 的 `data/demo_*/obs` 与 `actions`，按 demo 切分并检查各键与动作定义；将上例 x 替换为实际可见特征，h 替换为因果历史（不得使用未来帧、物体真值等不可部署变量）。先用 20–50 条轨迹、最多 5000 个训练帧、k=5/10/20；实际运行量和内存依特征维度而变，CPU 可先做小样本诊断。未下载或执行真实数据实验。

排查顺序：时间戳与动作单位 → 任务/阶段是否混合 → 近邻是否足够近 → 视频中是否存在遮挡、暂停或多种有效策略 → 再测试历史/传感器。对于归一化动作，0.02 m 不可直接套用。

## 8. 近期论文与实践收益/成本

Agentic Data Curation Table 2–3 的作者结果如下；教师、初始生成数据和最终数据列采用同一任务评估，但训练配方也可变化。

| 设置 | 原公开数据 | 初始教师数据 | 最终学生 |
|---|---:|---:|---:|
| LIBERO-Long / SmolVLA（10任务） | 71.4% | 33.4% | 93.6% |
| RoboTwin / pi0.5（5任务） | 47.6% | 82.8% | 96.8% |

每个多任务套件每任务 50 个留出场景。论文还报告，在 Insert Plate 数字孪生实验中调整另一只手的腕部相机视角、保持 1000 条示教，成功率从 89.5% 到 95.0%；LIBERO-Long 中消除停顿后，冻结现象从 42% 到 2%。这些为作者的具体干预报告，不等于条件方差诊断本身带来的收益。多任务实验同时调整采集和训练（如 SmolVLA 执行动作块长度），不能把全部提升归于数据筛选。

成本不低：附录 D 的 11 个单任务改进共 173 个训练作业、47358 条计费示教。今天的离线审计是便宜的前置筛查，而不是复现整个 Agent 系统；不应据此宣称节约了特定 GPU-hours。另一项 2026-11-17 的 [真机数据质量研究](https://arxiv.org/abs/2611.22388) 报告主动搜索示教使选臂正确率从 50% 到 100%，但本文仅核实摘要、未核实全文实验口径。

## 9. 公平实验与验收

| 组别 | 只改变一项 |
|---|---|
| A | 原始成功示教 |
| B | 随机等量筛选（控制数据量） |
| C | 审计后修复高歧义段，重新采集等量数据 |
| D | 原数据 + 部署可用历史/传感器 |

C 与 B 比较数据修复，D 与 A 比较输入信息。固定策略 checkpoint、动作表示、训练步数、batch、控制频率和测试初态；至少 3 个训练种子，先用 50 个配对初态冒烟，再根据置信区间扩容。报告闭环成功率、停顿率、每阶段失败率、样本数、GPU-hours、p95 延迟及峰值接触力。可预设开发集停顿率相对下降 30%、独立集成功率不退化为工程试验目标（非论文结果）；不确定性过大时继续采样，不宣称显著。若动作差下降但成功率降低，停止推广并查明是否删除了有效恢复行为。若原数据近邻差低、失败来自控制延迟或 OOD，则优先修控制链路或覆盖度，不必增加此模块。

## 10. 课后题与今日行动

1. 相同观测对应 ±10 mm 等概率动作，最小 MSE 是多少？答：100 mm²。
2. 增加历史后误差降低，是否足以证明真机成功率提高？答：否，仍需独立闭环验证。
3. 高动作方差是否一定意味着坏示教？答：否，可能是多个有效策略或近邻匹配误差。

今天可以直接做什么：抽取 20 条成功轨迹的观测、执行动作和 episode ID，按任务画出高分片段，回看最异常的 10 段；如果发现静止画面下动作突然改变，先核查阶段信息和传感器同步，再决定是否重采数据。无需先重训大模型。

## 11. 参考文献与进度

- de Haan, Jayaraman, Levine, Causal Confusion in Imitation Learning, NeurIPS 2019: https://arxiv.org/abs/1905.11979
- Mandlekar et al., What Matters in Learning from Offline Human Demonstrations for Robot Manipulation, CoRL 2021: https://arxiv.org/abs/2108.03298
- Zhu et al., Agentic Data Curation, 2026-12-03: https://arxiv.org/abs/2612.06252
- Maniformer Real-World Manipulation Team et al., Hidden Variables Behind Real-Robot Data Quality, 2026-11-17: https://arxiv.org/abs/2611.22388

第051–060讲学习周期：8/10；下一讲059。今日聚焦数据条件方差诊断，区别于005的分布偏移、001的信念状态建模与028的主动采集。历史目录核查未发现同标题，历史转录不保证细节完全不重合。

实验记录（合成数据，实际执行）：仅 x：2.032 / 459.04 mm² / 0.0144；x 与 h：0 / 0 mm² / 0.0300。训练集 600 帧，测试集 200 帧，未使用 GPU。
