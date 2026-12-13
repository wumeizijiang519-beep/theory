# 第062讲｜归一化流与动作块的精确似然

2026-12-14 · VLA / 生成式策略 / 强化学习后训练 · 难度：四星（进阶）

前置：概率密度、Jacobian（003）、Flow Matching（007）、重要性采样（061）。

## 1. 实际瓶颈与收益

当 VLA 已能生成连续动作，但需要接入 PPO/GRPO 时，如何获得可靠的动作概率比？Flow Matching 的 MSE 不是动作对数概率。归一化流（Normalizing Flow）用可逆变换构造显式密度，使同一个动作块既能进行最大似然模仿学习，也能在满足采样条件时用于策略梯度。代价是可逆结构限制和逆向生成延迟；若只做 BC，现有生成头已足够，则不必更换。

## 2. 热点事件 → 理论机制 → 科研启示

2026-12-10，Ruichen Deng 等（宾夕法尼亚大学、澳大利亚国立大学）提交 STARFlow Policy 预印本。其动作流采用交替时间方向的自回归可逆模块，观测条件下并行评分、逆向逐步采样；对加噪示教最大化似然，并可将语言计划与连续动作联合评分。与061讲的采样滞后校正不同，本讲研究密度本身如何构造。作者报告的实验尚非独立复现。

[作者 Figure 1：模型结构及应用](https://arxiv.org/html/2612.16334v1/figures/starflowpolicy_teaser.png)；[项目主页](https://starflow-policy.github.io/)；[论文代码入口](https://github.com/GMLR-Penn/STARFlow-Policy)（本期未验证代码可运行）。原图在线查阅成功，下载失败，故保留链接。

## 3. 理论起源与学术谱系

Laurent Dinh、Jascha Sohl-Dickstein、Samy Bengio 共同发表 ICLR 2017 Real NVP，以可逆耦合层实现精确密度。Ruichen Deng 与 Jiatao Gu 均以宾夕法尼亚大学为署名单位，共同发表 STARFlow Policy（2026），将可逆生成用于机器人动作。上述为可核实的共同作者关系，不推断师承或直接传承。[Real NVP](https://research.google/pubs/density-estimation-using-real-nvp/)；[STARFlow](https://arxiv.org/abs/2612.16334)。

## 4. 数学推导：从噪声到可计算密度

设动作块 $A\in\mathbb R^{H\times d}$，展平为 $a\in\mathbb R^D$，$D=Hd$，条件 $c$ 包含当前图像、语言和本体状态。令可逆编码 $z=f_\theta(a;c)$，基础分布为标准高斯。概率质量守恒给出

$$p_\theta(a|c)\,da=p_Z(z)|\det J_f(a;c)|\,da.$$

取对数并代入高斯密度：

$$\log p_\theta(a|c)=-\tfrac D2\log(2\pi)-\tfrac12\|f_\theta(a;c)\|^2+\log|\det J_f|.$$

直接求任意矩阵行列式昂贵。采用仿射耦合，拆分动作 $a=(a_1,a_2)$：

$$z_1=a_1,\quad z_2=(a_2-m(a_1,c))\odot\exp[-s(a_1,c)].$$

Jacobian 为块下三角，右下块是 $\operatorname{diag}(e^{-s})$，故

$$\log|\det J_f|=-\sum_j s_j,\qquad a_2=m(z_1,c)+z_2\odot e^s.$$

交换分块或时间顺序并堆叠多层，可以建模跨时间依赖。训练时最小化 $-\mathbb E\log p_\theta(a|c)$；示教集中在低维区域时可先加小幅高斯噪声，明确此时学习的是平滑后的分布，而非原始离散经验测度。

与007讲不同，Flow Matching 学习速度场；连续可逆 ODE 也可通过散度积分获得似然，但普通速度回归损失并不等于似然，计算开销亦不同。

## 5. 数值算例：时间相关性与概率比

简化为两个时间步、每步一维标准化位移：$a_1=z_1$，$a_2=0.8a_1+0.6z_2$。两步边际方差均为1，相关系数为0.8。取 $a=(1,0.8)$，逆变换得到 $z=(1,0)$。

$$\log p(a)=-\log(2\pi)-0.5-\log(0.6)\approx-1.8271.$$

独立标准高斯 baseline 的 log-density 为 $-\log(2\pi)-0.82\approx-2.6579$，两者密度比约2.30。相关模型可为协调动作赋予更高密度，但高似然不等于高回报或安全。

若生成计划 $Y$，则联合概率满足 $p(Y,a|c)=p(Y|c)p(a|c,Y)$；GRPO/PPO 可用同一原始样本在新旧策略下的联合 log-density 差构造比率。执行裁剪、去噪或前缀截断后，不能把整块密度当作执行动作的边际密度。若固定后处理独立于策略参数，可以把原始提案定义为环境的随机决策变量，再由环境执行固定映射。若映射本身随参数变化，需要额外处理其影响。061讲的策略滞后问题仍然存在。

## 6. 工程变量与控制闭环

| 变量 | 接口 | 形状或单位 |
|---|---|---|
| A | 关节或末端动作 | B×H×d，rad/m |
| a,z | 标准化动作、噪声 | B×D，无量纲 |
| m,s | 条件均值、log-scale | B×D/2 |
| logp | 原始动作块对数密度 | B，无量纲（固定参考测度） |
| E | 实际执行前缀长度 | 控制步 |

闭环：同步视觉和编码器 → 编码条件 → 采样噪声 → 逆流解码 → 记录原始提案及行为 logp → 反归一化、安全检查、执行前缀 → 获取新观测与奖励 → 更新策略并重新规划。底层碰撞、限位、力和急停约束独立运行。动作单位变换会改变密度数值；对固定且相同的可逆归一化，概率比中的常数 Jacobian 抵消。

## 7. 最小可复现实验（MVP）

Python 3.10+；`pip install numpy`。以下代码用 CPU 生成10000个二维样本，比较独立标准高斯与已知参数的仿射流，并检查可逆性；没有训练大模型。

```python
import numpy as np
rng = np.random.default_rng(7)
z = rng.normal(size=(10000, 2))
a = np.column_stack([z[:, 0], 0.8*z[:, 0]+0.6*z[:, 1]])
def logp(a, m=0.8, s=0.6):
    u = np.column_stack([a[:, 0], (a[:, 1]-m*a[:, 0])/s])
    return -np.log(2*np.pi)-0.5*(u*u).sum(1)-np.log(s)
base = logp(a, 0., 1.)
flow = logp(a)
print(np.corrcoef(a.T)[0,1], -base.mean(), -flow.mean(), (flow-base).mean())
u = np.column_stack([a[:,0], (a[:,1]-.8*a[:,0])/.6])
print(np.max(np.abs(u-z)))
```

实际运行：相关系数0.804939，baseline NLL 2.833809，流 NLL 2.312006（nats/二维样本），下降0.521803，逆变换最大绝对误差4.44e-16。合成数据正是由该流生成，因此这是正确性测试，不是模型泛化证据。

迁移实验：使用 [robomimic](https://github.com/ARISE-Initiative/robomimic) 的公开 Square low_dim 示教，按 episode 划分，先取20–50条轨迹，H=8，按真实动作维度设置 d，最多5000个窗口起步。固定观测编码器，只训练独立条件高斯和2–4层仿射耦合头，建议 batch=128、Adam lr=3e-4、log-scale 限幅[-3,3]。CPU 可做冒烟，训练时间未测。验收：浮点32往返误差小于1e-5（标准化坐标）、同一策略重评分的比率接近1、留出 NLL 有改善，且闭环性能不退化。若不通过，先查动作单位、窗口跨 episode、归一化，再查 logdet 符号、逆向顺序和非有限值。真实数据训练及真机验证本期未执行。

## 8. 近期论文与实践收益、成本

STARFlow 的 RoboTwin Easy 双臂交接任务（Table 4、§8，每组50次）作者报告：

| 策略 | SFT | GRPO | 增量 |
|---|---:|---:|---:|
| 无计划 | 32/50（64%） | 46/50（92%） | +28 pp |
| 有语言计划 | 31/50（62%） | 44/50（88%） | +26 pp |

训练采用8张 L40S GPU、128个并行环境、16步×14维动作块，报告结果采用冻结浅层和停止尺度梯度的受限更新；总 GPU-hours 未核实。计划组达到90%训练成功率的轮数更少，但早期更新次数不同，不能直接证明样本效率翻倍。另在 LIBERO 同一 checkpoint 中，去掉 score denoising 使成功率98.35%降至96.45%；作者报告 RTX 4080 SUPER 上每10步动作块74.10 ms（非端到端控制 p95）。RoboDojo Table 17 中 STARFlow 成功率6.79%，参考 π0.5 为6.93%，排行榜 WALL-OSS-1.0-lite 为34.97%，训练协议不完全匹配。精确似然并不保证全面胜出。

## 9. 公平实验、误区及验收

A：独立条件高斯；B：仿射耦合流；C：现有 Flow Matching 动作头；D：B 加相同奖励预算的 RL；E：C 加适配该生成头的 RL。A/B 隔离相关性建模，B/D 比较奖励后训练；D/E 还需匹配优化步数与计算预算，不能只比最终分数。固定数据、骨干、动作维度、执行窗口、初态、评价种子；报告留出 NLL（只在同一测度与可比似然下比较）、成功率、GPU-hours、真实交互数、推理 p50/p95、控制频率。先做3种子仿真，真实部署前必须通过独立安全检查。建议工程目标：等交互预算成功率改善且 p95 不超过既有控制时限，否则回退。若已有简单高斯残差头足以完成 RL，先采用该低成本 baseline。

常见误区：把 log-density 当概率（连续密度可大于1）；把似然当价值；忽略 logdet；用裁剪后动作替代原始样本；把精确密度等同于稳定 RL。

## 10. 课后题与今天可以直接做什么

1. 若尺度为2，编码方向 logdet 是多少？答：单维为 -log 2。
2. 两个模型在同一动作块的 log-density 相差 log 3，概率比是多少？答：3。
3. 原始提案裁剪后能否直接使用原始密度作为裁剪分布密度？答：不能，裁剪可能产生边界概率质量。

今天先运行上述脚本，再检查现有动作头是否真正提供采样分布的 log_prob；记录原始动作、执行前缀和 log_prob，先尝试小型条件流或高斯残差头，不必立即重训 VLA。

## 11. 参考文献与进度

- Dinh et al., Real NVP, ICLR 2017：https://arxiv.org/abs/1605.08803
- Lipman et al., Flow Matching for Generative Modeling, ICLR 2023：https://arxiv.org/abs/2210.02747
- Deng et al., STARFlow Policy, 2026-12-10：https://arxiv.org/html/2612.16334v1 （Figure 1、Table 4、§4.5、§8、Table 17）

061–070周期：2/10；下一讲063。依据历史索引001–061核查，无直接重复标题；部分历史原文恢复不全，无法排除局部重合。
