# 第049讲｜共形预测：世界模型的不确定性如何获得统计保证

> 2026-12-01 · 世界模型 / 统计学习 / 鲁棒控制 · 难度 4/5
>
> 前置：概率分布、条件概率、分位数、潜在动力学（第012讲）、认知不确定性（第028讲）。目标：理解有限样本覆盖率、轨迹级校准和策略迁移导致的保证失效。

## 1. 热点事件 → 理论机制 → 科研启示

2026-11-24 发布的 [Simulator-as-Proxy World Model for Robot Manipulation（SimPWM）](https://arxiv.org/abs/2611.32786) 通过显式几何代理干预测试视频世界模型是否尊重对象状态。论文报告，在 DROID 未见场景中，固定刚性物体时，MiniMax-H3 生成视频的物体抬升比例由 42% 降至 10%，LTX-2.3 则由 57% 降至 49%。这是作者报告的干预实验，不是闭环成功率，也不是共形预测实验。

理论机制：即使视觉预测看起来合理，仍可能违反真实物体状态。应区分表征是否充分、预测是否校准、决策是否安全这三个问题。科研启示：对预测残差进行统计校准前，先检验残差是否真正响应物体状态与动作干预；对未见策略单独检验覆盖率。

作者原始资料：[SimPWM 项目页](https://sim-pwm.pages.dev/)；[论文](https://arxiv.org/abs/2611.32786)。本讲不将自绘示意图冒充论文原图。

## 2. 理论起源与学术谱系

- Vladimir Vovk、Glenn Shafer：共同撰写 2008 年 JMLR 共形预测教程，将交换性、秩统计量与分布无关预测集合系统化。[原文](https://www.jmlr.org/papers/v9/shafer08a.html)。
- Ryan J. Tibshirani、Rina Foygel Barber、Emmanuel J. Candès（与 Aaditya Ramdas）：共同发表于 NeurIPS 2019 的工作将预测集合推广到已知或可估计密度比的协变量偏移情形。[原文](https://arxiv.org/abs/1904.06019)。

以上是可由共同署名核实的学术合作关系，不推断未经核实的师承。统计预测集合 → 加权校准 → 机器人潜空间鲁棒决策，是本讲的理论发展脉络。

## 3. 从预测误差推导有限样本覆盖率

给定训练后冻结的世界模型 $f_\theta$，预测下一时刻表示：

$$\hat z_{t+1}=f_\theta(z_t,a_t),\quad z_{t+1}=E(o_{t+1}).$$

模型的预测误差本身不是概率。定义非一致性分数（nonconformity score）：

$$r_i=\|z_{i+1}-f_\theta(z_i,a_i)\|_2.$$

在独立于模型训练的校准集中，计算 $n$ 个分数，按升序记为 $r_{(1)},\ldots,r_{(n)}$。目标误覆盖水平为 $\alpha$，取

$$k=\lceil(n+1)(1-\alpha)\rceil,\qquad q=r_{(k)}.$$

若 $k>n$，令 $q=+\infty$，而不是偷偷截断到最大样本。对新输入 $x=(z,a)$ 构造集合：

$$C(x)=\{y:\|y-f_\theta(x)\|_2\le q\}.$$

**推导：** 在冻结模型与评分规则、校准及测试样本可交换的条件下，打破并列后的测试分数秩在 $1,\ldots,n+1$ 上均匀。若该秩不大于 $k$，测试分数必不超过第 $k$ 个校准分数。因此

$$\Pr(Y_{\rm test}\in C(X_{\rm test}))\ge \frac{k}{n+1}\ge 1-\alpha.$$

这是对校准数据与新测试样本联合随机性的边际覆盖保证。它不要求高斯残差，但不保证任意单个输入的条件覆盖率，也不代表概率为 $1-\alpha$ 的任务成功或安全。

## 4. 数值算例与工程对应

教学假设：将世界模型输出转换为物体位置，使用 19 个独立校准 episode 的单步误差，单位 mm，排序后为：

    1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
    6, 7, 7, 8, 8, 9, 11, 14, 20

取 $\alpha=0.10$，得到 $k=\lceil20\times0.9\rceil=18$，半径 $q=14$ mm。若预测物体一维位置为 120 mm，区间即 [106,134] mm。真实位置 132 mm 属于集合，137 mm 不属于。若改为 $\alpha=0.05$，第19个误差为20 mm，区间更宽；若要求99%覆盖，19个样本不足以给出有限的标准分裂共形阈值。

| 变量 | 实际含义与实现 | 单位 |
| --- | --- | --- |
| $o_t$ | RGB、深度、关节/触觉观测 | px、m、rad、N |
| $a_t$ | 控制指令，如末端位置增量 | m、rad |
| $z_t$ | 冻结编码器输出 | 依定义归一化 |
| $r_t$ | 预测残差的范数 | 物理量或无量纲 |
| $q$ | 校准阈值，与残差同尺度 | 同 $r_t$ |
| $\alpha$ | 目标误覆盖比例 | 无量纲 |

同一个潜变量中不能未经尺度处理就混合 mm、rad、N。评分函数须在校准前固定；可用训练数据估计标准差后定义标准化残差。

## 5. 长时序控制：为何不能按帧直接校准？

同一条 rollout 中连续帧强相关。把 50 条轨迹的 5000 帧当作 5000 个独立校准样本，会错误夸大数据量。将整个固定长度 $H$ 的 episode 当作一个样本，定义最大误差：

$$R_i=\max_{1\le t\le H}r_{i,t}.$$

用相同秩规则校准 $R_i$ 得到 $q_H$。若完整校准轨迹和新轨迹可交换，则

$$\Pr\left(\forall t\le H:r_{{\rm test},t}\le q_H\right)\ge1-\alpha.$$

证明来自事件等价：整条轨迹都通过，当且仅当最大分数通过。轨迹内部允许时间依赖，但轨迹长度、策略、评分与停止规则需要保持可比。若阈值影响后续动作，部署轨迹可能已不再满足交换性，需要重新校准或另建有效保证。

控制闭环（教学方案）：采样候选动作 → 世界模型预测 → 构造校准预测集合 → 在集合内评估最坏任务代价 → 执行短前缀 → 获取真实观测 → 检测超界并采用已验证的安全回退。底层限位、碰撞和力限制仍独立工作。

若 $J(y,a)$ 表示成本，教学形式的鲁棒选择为

$$a^*=\arg\min_{a\in\mathcal A}\sup_{y\in C(z,a)}J(y,a).$$

此式不自动获得闭环安全证书：覆盖事件之外、潜表示遗漏物理量、候选选择偏差、以及最坏情况优化不充分，都可能使保证失效。

## 6. 策略变化：加权共形的基本思想

假设源策略与部署策略诱导输入分布 $P_X,Q_X$，且给定 $X=(S,A)$ 后物理条件机制不变，即 $P(Y|X)=Q(Y|X)$，同时 $Q_X\ll P_X$。

$$w(x)=\frac{dQ_X}{dP_X}(x),\qquad w(s,a)=\frac{d^{\pi_{\rm deploy}}(s)}{d^{\pi_{\rm source}}(s)}\frac{\pi_{\rm deploy}(a|s)}{\pi_{\rm source}(a|s)}.$$

这里 $d^\pi$ 表示所定义采样时刻或混合时刻下的状态占用分布。只有初始状态分布一致而非整个占用一致时，不能简单删除前一项。密度比要求共同支持；确定性策略可能使比率不可定义。

对新输入 $x_*$，给校准分数 $r_i$ 的归一化权重为

$$p_i=\frac{w(x_i)}{\sum_{j=1}^n w(x_j)+w(x_*)},\quad p_*=\frac{w(x_*)}{\sum_{j=1}^n w(x_j)+w(x_*)}.$$

在 $+\infty$ 处放入权重 $p_*$，以该离散分布的 $1-\alpha$ 分位数作为阈值。已知正确密度比时，加权交换性支持目标分布下的边际保证；估计权重、支持不足和条件机制变化都须另行处理。[Tibshirani et al., 2019](https://arxiv.org/abs/1904.06019)。

## 7. 算法伪代码

以下为教学实现：每个校准元素是同一固定协议下的独立轨迹，模型在校准前冻结。

~~~python
import math
import numpy as np

def calibrate(episodes, model, alpha=0.10):
    scores = []
    for ep in episodes:
        residuals = [
            np.linalg.norm(y - model(x))
            for x, y in ep
        ]
        scores.append(max(residuals))
    n = len(scores)
    if not n or not 0 < alpha < 1:
        raise ValueError("invalid calibration data")
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else np.sort(scores)[k - 1]

# Calibrate before test; do not retune on test outcomes.
q = calibrate(calibration_episodes, frozen_model)
# For each candidate, evaluate plausible outcomes
# and apply an independently validated safety layer.
~~~

若在评测中遇到无限阈值，应报告数据不足或选择保守回退，而非当成正常通过。真实部署还需同步时间戳、保证动作与下一帧对应，并评估端到端延迟。

## 8. 近期论文案例：LUCID（2026-10-06）

[Modeling Latent Disturbances for Robust Decision-Making in World Models](https://arxiv.org/abs/2610.07599)，Junwon Seo、Andrea Bajcsy。

方法增量：在概率潜动力学模型上定义带 KL 距离与分布内约束的扰动集合，以共形预测校准，再优化不利但合理的潜在未来。它不是简单地给确定性 latent 加任意噪声。

| 真机指标 | 对照 → LUCID | 改变 |
| --- | --- | --- |
| 安全过滤失败率（论文报告） | 44% → 13% | -31 pp |
| 采样验证式引导成功率 | 35% → 70% | +35 pp |

实验是 Franka 上的煎蛋转移任务。作者对名义动力学过滤与鲁棒过滤进行比较；采样验证采用微调 $\pi_{0.5}$，每次 8 个候选、每段16个动作、每方法20次试验，并比较 nominal 与无分布内约束的扰动。以上数字来自论文报告，不能归因于共形校准单一因素。小样本、任务专用模型和潜空间物理有效性限制外推；不是安全认证。

作者原图入口：[项目页](https://junwon.me/LatentDisturbance/)；论文 Figure 8（真机结果）和 Figure 9（候选引导），见原论文。未嵌入未取得的原图。

## 9. 可复现实验设计

教学建议：使用公开仿真操作任务，固定同一策略 checkpoint、世界模型、初始状态、动作 chunk、预算与随机种子。训练、校准、测试按 episode 划分，禁止帧级泄漏。

| Baseline | 唯一主要差异 |
| --- | --- |
| A：名义世界模型 | 不使用预测集合 |
| B：经验固定阈值 | 使用验证集经验阈值 |
| C：单步共形 | 使用秩修正后的单步阈值 |
| D：轨迹共形 | 将评分改成固定时域最大值 |
| E：目标策略重校准 | D 的校准数据改为部署策略 |

先以固定动作轨迹离线比较真实覆盖率与集合宽度；再做闭环实验，记录成功率、误触发、漏触发、超时、回退次数、峰值显存、GPU 端到端延迟，并以 episode 为单位统计置信区间。E 需固定校准预算；如果策略改变，不能套用旧覆盖保证。另测视觉扰动、物理摩擦变化、动作噪声，分别说明何时是协变量偏移，何时是条件机制变化。

## 10. 常见误区、课后题与参考

误区：90%覆盖不等于90%安全；预测集合很宽也可能达到覆盖；同一批数据不能任意调阈值再宣称严格保证；ID 召回保证并不保证所有 OOD 都被检出。

自测：
1. $n=49,\alpha=0.10$ 时取第几个排序分数？答：45。
2. 100步每步边际覆盖90%，能否声称全轨迹覆盖90%？答：不能；用轨迹级最大分数或其他有效联合校准。
3. 为什么换部署策略后即使世界模型参数未变也可能失去校准？答：状态动作占用分布可能发生变化，交换性不再成立。

参考资料：
- [Shafer & Vovk, A Tutorial on Conformal Prediction, JMLR 2008](https://www.jmlr.org/papers/v9/shafer08a.html)
- [Tibshirani et al., Conformal Prediction Under Covariate Shift, NeurIPS 2019](https://arxiv.org/abs/1904.06019)
- [Seo & Bajcsy, LUCID, 2026](https://arxiv.org/abs/2610.07599)
- [Liao et al., SimPWM, 2026](https://arxiv.org/abs/2611.32786)

**一句话总结：共形预测校准的是明确定义的随机事件及其覆盖率，而不是给机器人直接颁发安全证书。**

进度：第049讲，第041–050周期第9/10讲；下一讲050。第031–044讲的完整历史主题尚未全部找回，因此无法完全排除与缺失讲义的重合。
