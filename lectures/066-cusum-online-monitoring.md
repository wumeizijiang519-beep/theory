# 第066讲｜CUSUM 序贯变化检测：从单帧报警到可靠闭环

2026-12-19 · 具身智能理论学习 · 难度：4/5

前置：概率密度、对数似然、POMDP（001）、运行时验证（039）、任务时域（065）。本讲专门研究未知故障起点下的统计停止规则，而非重复讲解实时控制或共形校准。

## 1. 实际瓶颈

VLA/WAM 或 Robot-Use Agent 执行时，监测器可能连续输出异常分数。单帧阈值容易被遮挡或噪声触发，阈值过高则会漏掉持续的小偏差。CUSUM（累积和）用一个标量状态积累证据，适合持续滑移、跟踪残差升高或动作执行偏离等可观测且持续的变化。不需要重新训练策略；但瞬态危险必须交给独立安全控制，不能等待证据积累。

## 2. 热点事件 → 理论机制 → 科研启示

2026-12-15 公开的 Glancer（[原文](https://arxiv.org/html/2612.24607v1)，[Figure 1 作者图](https://arxiv.org/html/2612.24607v1/teaser.png)）将子任务完成与执行异常统一为在线视觉判别问题。4B 模型从当前及历史 RGB 帧输出分数，按阈值触发上层规划或恢复。作者在 A800 上报告流式检查 29.0 ms/次（34.5 FPS），不是整机控制频率。在 RoboDyna LoadTrain 仿真中，实际 10 Hz 相机与 67 ms p50 检查延迟下，两次连续确认获得 41/50 成功；固定计时器为 37/50；保持模型不变降至 1 Hz 时仅 6/50（Table 8）。

论文用阈值与连续确认，并未提出本讲的 CUSUM。科研启示：固定监测器和策略，单独对比停止规则，明确误报、漏报、检测延迟与任务成功率的关系。动态短暂事件不一定适合 CUSUM；持续故障才是本讲主要对象。近期热点扫描还发现 StreamRUA（[2026-12-16](https://arxiv.org/abs/2612.26902)）关注排队命令过时与执行前重验，两者均说明实时输出不等于可靠闭环。作者图链接已定位，但图像抓取失败，未冒充作者原图。

## 3. 理论起源及谱系

E. S. Page 在剑桥统计实验室提出 CUSUM（1954）；George V. Moustakides 于 1986 年证明 Page 停止规则在已知独立分布及 Lorden 最坏条件平均延迟准则下的最优性。Abraham Wald 与 Jacob Wolfowitz 于 1948 年共同证明 SPRT 的最优性：这是两个固定假设的序贯检验，和未知变化点的 CUSUM 不同。现代 Glancer 论文由 Xudong Li 等人合作完成。上述经典合作关系以原论文署名为证；Page 与 Moustakides 是理论承继关系，不推断师承。

## 4. 数学推导

设离散观测 $x_t$ 为标准化监测残差，正常密度 $f_0$，故障后密度 $f_1$，未知变化发生在 $k$。假设给定变化点后各样本独立，且两密度支持兼容。对于候选变化点，正常前缀的似然相消：

$$L_{k,t}=\log\frac{\prod_{i=1}^{k-1}f_0(x_i)\prod_{i=k}^{t}f_1(x_i)}{\prod_{i=1}^{t}f_0(x_i)}=\sum_{i=k}^{t}\ell_i,$$

$$\ell_i=\log\frac{f_1(x_i)}{f_0(x_i)}.$$

对未知变化点取最大值并允许无变化假设（得分为零）：

$$S_t=\max\left(0,\max_{1\le k\le t}L_{k,t}\right).$$

旧候选的得分都加上同一项，新候选仅含当前项，因此

$$\boxed{S_t=\max(0,S_{t-1}+\ell_t)},\qquad S_0=0.$$

停止时刻为 $\tau_h=\inf\{t:S_t>h\}$。正常时 $E_0[\ell]=-D_{KL}(f_0\|f_1)$，故障后 $E_1[\ell]=D_{KL}(f_1\|f_0)$。由此正常漂移为负、故障漂移为正。计算仅需每次一个标量更新。阈值不是概率，不能直接设成 0.95 来表示 95% 置信度。

若 $f_0=\mathcal N(0,1)$、$f_1=\mathcal N(d,1)$，则

$$\ell_t=-\frac{(x_t-d)^2}{2}+\frac{x_t^2}{2}=dx_t-\frac{d^2}{2}.$$

故障后平均增量为 $d^2/2$。忽略反射、初始状态及越界量的粗略延迟尺度为 $2h/d^2$ 个样本，并非精确期望或最坏延迟保证。真实系统还须加上采集、推理和调度时间。

## 5. 数值算例及工程对应

取 $d=0.8$，$h=2$（仅教学），初始 $S=0$，观测依次为 0.2、1.1、1.4、-0.5、1.5、1.2。20 Hz 下每个采样周期 50 ms。

| 样本 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| 对数增量 | -0.16 | 0.56 | 0.80 | -0.72 | 0.88 | 0.64 |
| CUSUM | 0 | 0.56 | 1.36 | 0.64 | 1.52 | 2.16 |

第六次报警。真实残差可用 $x=(e-\mu_0)/\sigma_0$，其中 $e$ 是毫米级跟踪误差、牛顿级力残差或经过变换的视觉分数；按任务阶段估计正常均值与标准差，避免混用单位。对于判别概率，若训练先验为 $q$ 且分数经过概率校准，才可用 $\ell=\operatorname{logit}(p)-\operatorname{logit}(q)$ 近似类条件密度比；重叠视频窗口仍有相关性。

| 变量 | 接口 | 单位/形状 |
|---|---|---|
| e | FK、力传感器或视觉监测器 | mm、N 或无量纲；[B,T] |
| x | phase-specific normalizer | 无量纲；[B,T] |
| S,h | monitor state / threshold | nats；[B]、标量 |
| t_obs,t_alarm | 单调时钟 | s；[B,T]、[B] |

控制闭环：新观测 → 独立硬件安全检查 → 监测分数 → 归一化及 CUSUM → 若越界请求受控暂停与复核 → 规划器恢复或终止 → 确认新阶段后重置。每条样本按采集时间去重；超时、无观测和安全异常走独立路径，不把缺测当零残差。

## 6. 最小可复现实验（MVP）

Python 3.10+、NumPy 1.22+。合成独立噪声；每组5000条、100帧、20 Hz，故障从索引60持续至99，均值偏移0.8个标准差。正常校准集与测试集独立；两算法共用测试噪声。使用正常整轨迹最大得分的95%分位作阈值，匹配整段误报预算，而非每帧误报。代码已执行。

```python
import numpy as np
rng = np.random.default_rng(7)
B, T, tau, hz, d = 5000, 100, 60, 20, .8

def scores(x):
    s = np.zeros(len(x)); c = np.empty_like(x)
    for t in range(x.shape[1]):
        s = np.maximum(0, s + d*x[:, t] - d*d/2)
        c[:, t] = s
    return x, c

cal = rng.normal(size=(B,T))
noise = rng.normal(size=(B,T))
thresholds = [np.quantile(z.max(1),.95,method='higher')
              for z in scores(cal)]

def evaluate(noise):
    fault = noise.copy(); fault[:,tau:] += d
    for h, z0, z1 in zip(thresholds,scores(noise),scores(fault)):
        hit = z1 > h
        early = hit[:,:tau].any(1)
        post = hit[:,tau:]; found = post.any(1)
        ok = ~early
        delay = np.where(found,post.argmax(1)+1,T-tau)
        print('h=%.3f FA=%.3f early=%.3f recall=%.3f capped_ms=%.1f' % (
            h,(z0>h).any(1).mean(),early.mean(),found[ok].mean(),
            delay[ok].mean()*1000/hz))

evaluate(noise)
cor = noise.copy()
for t in range(1,T):
    cor[:,t] = .8*cor[:,t-1]+.6*noise[:,t]
print('AR(1), reuse iid thresholds:')
evaluate(cor)
```

| 独立噪声测试 | 单帧 | CUSUM |
|---|---:|---:|
| 校准阈值 | 3.293 | 5.447 |
| 正常整轨迹误报 | 4.5% | 5.0% |
| 故障前误报 | 2.9% | 2.7% |
| 无早报条件下检出率 | 21.8% | 98.4% |
| 截断平均延迟（ms） | 1783.2 | 776.9 |

漏检按2000 ms计入截断延迟；不等同于只在检出样本上计算的平均延迟。故障前报警另计。将噪声替换为边际方差不变、相关系数0.8的 AR(1)，仍用原阈值，正常整轨迹误报分别为3.7%和73.0%。这项反例比正向结果更重要：相关性可以破坏独立模型的校准。阈值必须用完整、独立的真实轨迹重新校准，或采用条件密度比/降采样。

迁移入口：[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[Glancer 项目](https://jackie-li-0228.github.io/glancer-page/)。先导出正常与失败日志各50–100条，按任务/场景划分校准和测试。修改 Logger/Monitor，不动策略权重。初始检查频率10–20 Hz，扫描 d=0.5、0.8、1.0 与整轨迹误报预算1%、5%、10%；CPU即可，实际监测器前向耗时另测。先检查时间戳、单位、标签起点与自相关，再调阈值。校准或留出失败即停止部署；不得以该检测器替代限位、碰撞或急停。

## 7. 实践收益与成本、公平实验

论文作者报告：CaP-X 仿真 Stack 在每组100次下，从无监测75/100提高到 Glancer 86/100；Restack 从0/100至22/100（Table 7）。但新增监测和恢复共同变化，不能归因于 CUSUM。LIBERO-10 八任务中作者报告监测门控90%成功，对比周期检查89–93%，主要收益是减少上层调用；说明简单任务未必需要高频复杂判别。训练 GPU-hours 与部署 p95 本期未核实，纯RGB还无法可靠发现不可见力异常。

本期教学实测：在独立高斯持续偏移设定下，检出率增加76.6个百分点，截断延迟减少1006.3 ms；相关噪声时原阈值不再可用。没有进行真机实验，也不声称提升机器人成功率。

建议公平消融：A 单帧阈值，B 连续两帧或滑动均值，C CUSUM；固定监测模型、数据、检查频率、恢复规划器、任务初态与交互预算；各组独立校准至相同整任务误报率。报告事件级召回、误报/小时、检测延迟 p50/p95（同时报告漏检）、重规划次数、完整成功率、墙时及安全中断。用任务级 bootstrap 给区间；建议三种独立种子。开发验收建议：匹配误报预算后检出率提升且不超过任务允许延迟；没有收益则保留简单方案。对短暂窗口事件，连续确认或单帧触发可能更合适。

## 8. 常见误区与课后题

误区：将概率直接相加、把高帧率当独立样本、只报告检出后的延迟、用测试集选阈值、把报警当作成功恢复。

课后题：（1） d=1、x=0.2 时增量是多少？（2） 独立每帧误报1%，100帧至少一次误报概率是多少？（3） 为什么 AR(1) 数据不能复用独立噪声的阈值？参考答案：（1） -0.3；（2） $1-0.99^{100}\approx63.4\%$；（3） 连续证据相关，累积得分尾部改变，应按完整轨迹重新校准。

## 9. 今天可以直接做什么

在现有离线日志增加 score、phase、observation_time、fault_onset、alarm_time 五个字段，用同一条轨迹比较单帧、连续确认和 CUSUM，先画误报—召回—延迟曲线，再决定是否增加网络模块。

## 10. 参考文献与进度

- Page, 1954, [Continuous Inspection Schemes](https://doi.org/10.1093/biomet/41.1-2.100).
- Wald & Wolfowitz, 1948, [Optimum Character of the Sequential Probability Ratio Test](https://doi.org/10.1214/aoms/1177730197).
- Moustakides, 1986, [Optimal Stopping Times for Detecting Changes in Distributions](https://www.jstor.org/stable/2241476).
- Li et al., 2026-12-15, [Glancer](https://arxiv.org/abs/2612.24607), Tables 7–8, Fig. 1；[代码入口](https://github.com/Jackie-Li-0228/Glancer)，权重等开放状态未独立核验。
- Ma et al., 2026-12-16, [StreamRUA](https://arxiv.org/abs/2612.26902).

进度：061–070 周期第6讲（6/10）；下一讲067。已核对 GitHub README 与历史主题索引至065，未发现 CUSUM 独立讲次；历史原文未逐篇全文核查，不排除局部交叉。所有算例均为公开教学合成数据。
