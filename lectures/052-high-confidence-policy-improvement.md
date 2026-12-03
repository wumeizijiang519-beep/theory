# 第052讲｜高置信策略改进：给 VLA 自我进化设置统计验收门

2026-12-04 · 难度 5/5 · 前置：第008讲 Advantage、第037讲 Offline-to-Online RL、概率统计。

**核心问题：** VLA 每轮用自己的 rollout 继续训练，如何判断新 checkpoint 真正优于旧 checkpoint，而不是恰好在少量测试场景上得分更高？本讲研究模型版本级验收，与第044/049讲的预测集合校准、039讲的运行时验证不同。

## 一、热点事件 → 理论机制 → 科研启示

2026年11月27日，Zeyu Wang 等发布预印本 [Gated Recursive Self-Improvement for Robot Policies](https://arxiv.org/abs/2611.36868)。研究把递归数据采集、候选策略验收及训练程序改进纳入同一循环；候选与父策略在同一批新采样的验证初态上比较，不达标则保留原版本。作者以 OpenVLA-OFT 7B 在 LIBERO-Goal/Spatial 中验证，未给出真机安全保证。

[作者原始 Figure 2（系统架构）](https://arxiv.org/html/2611.36868v1/fig_framework.png)；[项目主页](https://gated-rsi.pages.dev/)。本讲的置信下界验收是教学扩展，不是论文原算法。关键科研问题是：能否把经验性的“分数不下降”升级为可解释的统计决策？

## 二、理论起源与学术谱系

| 时间 | 人物与合作关系 | 贡献 |
|---|---|---|
| 2015 | Philip S. Thomas、Georgios Theocharous、Mohammad Ghavamzadeh（ICML共同作者） | High Confidence Policy Improvement，利用回报下界筛选策略 |
| 2019 | Romain Laroche、Rémi Tachet des Combes（与 Paul Trichelair 合作，ICML） | SPIBB：离线数据覆盖不足时限制偏离行为基线 |

来源：[HCPI](https://proceedings.mlr.press/v37/thomas15.html)、[SPIBB](https://proceedings.mlr.press/v97/laroche19a.html)。以上为可核实合作关系，不推断师承。HCPI 研究离线评价保证，SPIBB 研究离线策略约束；今天采用可交互模拟器的配对直接评价，不需要估计轨迹重要性权重。

## 三、从经验验收到高置信改进

设任务初态从固定目标分布 $\mu$ 抽取，策略 $\pi$ 的任务成功指标为 $Y\in\{0,1\}$。定义

$$J(\pi)=\mathbb E_{s_0\sim\mu,\,\pi}[Y],\qquad \Delta=J(\pi_c)-J(\pi_b).$$

候选策略 $\pi_c$、父策略 $\pi_b$ 在同一组独立采样的初态分别运行。每个配对必须各自重置环境；随机策略需保证每个策略的边际采样正确。令

$$D_i=Y_i^c-Y_i^b\in\{-1,0,1\},\qquad \hat\Delta=\frac1n\sum_{i=1}^n D_i.$$

设 $n_+$ 为仅候选成功的场景数，$n_-$ 为仅父策略成功的场景数，则 $\hat\Delta=(n_+-n_-)/n$。配对利用任务难度相关性；方差为 $\operatorname{Var}(Y^c)+\operatorname{Var}(Y^b)-2\operatorname{Cov}(Y^c,Y^b)$，正相关时通常更省样本。

对独立配对、冻结候选及固定样本数，Hoeffding 不等式给出

$$\Pr(\hat\Delta-\Delta\ge t)\le \exp(-nt^2/2).$$

令右端为 $\delta$，得到单侧置信下界

$$L=\hat\Delta-\sqrt{\frac{2\ln(1/\delta)}{n}}.$$

仅在 $L\ge\epsilon$ 时接受候选（$\epsilon=0$ 表示非负改进；正数表示要求最小有意义增益）。在 $\Delta<\epsilon$ 时，误接受概率不超过 $\delta$。这是频率学保证，不代表给定已观测数据后候选有 $1-\delta$ 的后验概率更优。

若容忍最大退化 $\eta>0$，可使用 $L\ge-\eta$ 的非劣效验收。它允许退化，不等价于改进。下界较保守，可进一步研究配对经验 Bernstein 或预注册的精确检验。

## 四、机器人算例与多轮错误预算

假设 1000 对独立场景中，双方均成功 600 对、仅候选成功 140 对、仅父策略成功 40 对、均失败 220 对。父策略 SR=64%，候选 SR=74%，差值为10个百分点。

取 $\delta=0.05$，误差半径为 0.0774，下界约为 +2.26 pp。因此在该教学假设下可以接受非负改进，不能保证至少提升3 pp。如果只有200对，即使观测差仍为10 pp，下界约为 -7.31 pp，证据不足。

| 配对样本数 | 95%单侧误差半径 | 观测+10 pp时下界 |
|---:|---:|---:|
| 200 | 17.31 pp | -7.31 pp |
| 1000 | 7.74 pp | +2.26 pp |
| 3000 | 4.47 pp | +5.53 pp |

若连续12轮、每轮最多2个候选，整体误接受预算为0.05，可给每次比较 $\delta_{r,j}=0.05/24$。由 union bound，至少一次错误验收的概率不超过0.05（每次候选须在该轮独立验收集揭示前确定，条件概率保证成立；允许轮间自适应）。此时1000对的半径约11.11 pp，10 pp的提升不再足够。若随时查看结果并决定停测，固定样本界不再自动适用，应预设样本数或采用 anytime-valid 置信序列。

## 五、工程接口与控制闭环

| 变量 | 对应实现 | 单位 |
|---|---|---|
| $Y_i$ | 模拟器 success flag / 独立真机任务验收 | 0/1 |
| $D_i$ | 两版本 episode 结果差 | 无量纲 |
| $n$ | 配对初态数量，非视频帧数 | 对 |
| $\epsilon,L$ | 验收门限和下界 | 比例，乘100为pp |
| $\delta$ | 误验收概率预算 | 无量纲 |
| $T$ | 从开始到成功/失败的耗时 | s |

控制闭环（教学示意）：父版本 → rollout 与训练 → 冻结候选 → 新初态配对验证 → 通过则保留候选，否则回滚 → 下一轮采集。高频安全控制独立运行；版本级验收不能替代力矩、碰撞或接触监测。真实环境应采用可重置的匹配试验、随机执行顺序并记录磨损、时间与环境漂移。

```python
import math

def accept(parent, candidate, delta, epsilon=0.0):
    assert len(parent) == len(candidate) and len(parent) > 0
    assert 0 < delta < 1
    assert all(y in (0, 1) for y in [*parent, *candidate])
    n = len(parent)
    gain = sum(c - b for b, c in zip(parent, candidate)) / n
    lower = gain - math.sqrt(2 * math.log(1 / delta) / n)
    return lower >= epsilon, gain, lower
```

固定最终测试集不参与训练、验收、超参选择或 Agent 阅读；保存每轮 checkpoint hash、seed、任务初态、逐 episode 成败、失败原因及训练配置。

## 六、近期论文实验：递归自我改进

数据来源：[原文 §5–6、Tables 4–5、Appendix A](https://arxiv.org/html/2611.36868v1)。作者每轮门控200个场景，每套件独立 Fresh 测试1000个场景。结果为作者报告的仿真结果。

| 同协议比较 | 结果 |
|---|---|
| 固定GRPO，12轮，递归采集 vs 冻结采集者 | Goal Fresh +7.30 pp；Spatial Fresh +8.63 pp |
| BC，6轮，Spatial Official，严格门控 | 60.20% → 58.00% |
| BC，6轮，Spatial Official，无门控 | 59.33% → 45.53% |
| 完整RSI vs 调参后RL-18，Goal Fresh，6轮 | +2.20 pp；118.1 vs 229.9 GPU-hours |

门控组与无门控组的降幅分别为2.20、13.80 pp，差11.60 pp；这说明门控具有保护作用，并不表明每轮都真实进步。作者报告配对门控分差的标准差约3.4 pp。GPU成本含RL基线的213.4小时调参开销，不含LLM推理；不能把成本差全部归因于训练效率。论文使用逐场景配对 bootstrap，不能完整反映独立训练种子的波动；延长训练分析排除了一个失效种子，需谨慎解读。未独立复现。

## 七、科研实验设计与误区

建议研究 Confidence-Gated VLA Post-training：固定初始checkpoint、训练算法、种子、候选数、采集次数、评估初态分布、动作chunk与最大步数，对照 A 无门控、B 经验门控、C 固定置信门控、D 多轮错误预算门控。用相同验证预算比较门控本身，另做样本预算敏感性实验。所有方法共同使用封存的最终测试集；报告均值与跨训练种子方差、最差轮次退化、接受率、误接受/拒绝率（通过额外审计集估计）、GPU-hour和真机风险指标。对多任务采用预注册任务权重，额外报告最弱任务，避免平均值遮盖退化。注意门控验收使用的独立数据本身也有成本。

常见误区：训练奖励上升不等于泛化提升；相同场景不等于跨场景独立；反复使用同一验证集会产生适应性过拟合；统计非劣效不等于物理安全。

## 八、课后题与参考文献

1. 1000对中仅候选成功120对，仅父成功60对，差多少？答：+6 pp，95% Hoeffding下界约 -1.74 pp，不能通过零退化门控。
2. 每轮观察验收集后重新训练候选，再对同一批场景验收，原保证是否成立？答：不自动成立；候选依赖了验收数据。
3. 为什么不直接比较训练 loss？答：它优化的是代理目标，而不是固定目标分布上的闭环任务成功率。

参考：[Thomas et al., ICML 2015](https://proceedings.mlr.press/v37/thomas15.html)；[Laroche et al., ICML 2019](https://proceedings.mlr.press/v97/laroche19a.html)；[Wang et al., 2026-11-27](https://arxiv.org/abs/2611.36868)。

学习进度：051–060，2/10。核心收获：自我训练提供候选改进，独立验证决定哪些改进值得保留；统计验收与物理安全必须分别建立。
