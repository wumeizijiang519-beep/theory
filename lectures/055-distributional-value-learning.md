# 第055讲｜分布式价值学习：从期望回报到分位数 Critic

2026年12月7日 · 难度 4/5 · 强化学习 / VLA 后训练

前置：第008讲 Advantage、第009讲 Offline RL、第018讲 CVaR、第052讲高置信策略改进。本讲研究回报分布及分布式 Bellman 算子，不重复 CVaR 规划或共形预测。

## 1. 热点事件 → 理论机制 → 科研启示

2026年12月3日，Huang 等提交 [Levels of Embodied Intelligence](https://arxiv.org/abs/2612.05701)。作者审查24个代表系统的公开证据，认为样本中尚无系统满足其持续自主改进的全部判据；主要限制是物理运行时间短或缺少匹配对照。这是作者按特定标准作出的综述判断，并非证明所有机器人都不能自主进化。同期12月2日提交的 [DexScale](https://arxiv.org/abs/2612.04162) 将仿真、共享缓冲区与学习器解耦，支持持续训练期间调整任务与计算资源。

理论机制：持续收集的经验包含成功、失败与不同难度的动作，单一均值会隐藏回报异质性。研究启示：固定物理交互预算，检验分布式价值学习能否提高候选动作排序质量，同时设置冻结模型的对照；不能把生成候选次数当成新增真实经验。近期案例选择11月23日提交的 OVOGO。

## 2. 理论起源与学术谱系

- Marc G. Bellemare、Will Dabney、Rémi Munos：共同发表 ICML 2017 [A Distributional Perspective on Reinforcement Learning](https://proceedings.mlr.press/v70/bellemare17a.html)，提出 C51 的分布式 Bellman 学习框架。
- Mark Rowland：与上述三人共同发表 AAAI 2018 [Distributional Reinforcement Learning with Quantile Regression](https://arxiv.org/abs/1710.10044)，将固定类别概率表示改为固定概率水平的可学习分位数。
- Dabney、Munos 后续与 Georg Ostrovski、David Silver 合作发表 ICML 2018 [Implicit Quantile Networks](https://proceedings.mlr.press/v80/dabney18a.html)，用连续分位水平表示回报分布。

人物关系仅据共同作者记录确认，不推断导师关系。2017 C51 → 2018 QR-DQN / IQN → 2026 机器人离线价值学习，构成方法演进链；后者不等于直接复现 QR-DQN。

## 3. 数学基础：分布式 Bellman 方程

给定固定策略 $\pi$，令随机折扣回报为

$$Z^\pi(s,a)=\sum_{t=0}^{\infty}\gamma^t R_t,\qquad Q^\pi(s,a)=\mathbb E[Z^\pi(s,a)].$$

传统 Critic 学习均值；分布式 Critic 学习随机变量的概率律。条件于起始状态动作，环境转移、奖励及后续策略抽样均可能造成随机性。由拆分首步奖励得到

$$Z^\pi(s,a)\overset{D}{=}R+\gamma Z^\pi(S',A'),\quad A'\sim\pi(\cdot\mid S').$$

这里的等号是分布相等。两边取期望即可恢复普通 Bellman 期望方程。固定策略、有界回报且 $0\le\gamma<1$ 时，定义最大 Wasserstein 距离

$$\bar W_p(Z_1,Z_2)=\sup_{s,a}W_p(Z_1(s,a),Z_2(s,a)).$$

对两个目标共享奖励、下一状态和动作，再对后续回报使用最优耦合。平移不改变距离，乘以折扣因子使距离缩小：

$$\bar W_p(\mathcal T^\pi Z_1,\mathcal T^\pi Z_2)\le\gamma\bar W_p(Z_1,Z_2).$$

因此固定策略的精确分布算子是压缩映射；这一证明不自动适用于贪心控制、神经网络近似或离线分布偏移。

## 4. 分位数回归：从分布中提取决策信息

设累积分布函数为 $F(z)=\Pr(Z\le z)$，分位数函数为 $q_\tau=\inf\{z:F(z)\ge\tau\}$。分位数回归使用 pinball loss：

$$\rho_\tau(u)=u(\tau-\mathbf 1_{u<0}),\qquad u=y-q.$$

对连续分布，期望损失关于 $q$ 的导数为 $F(q)-\tau$；令其为零得到 $F(q)=\tau$。有原子质量时使用次梯度条件 $F(q^-)\le\tau\le F(q)$。用 $N$ 个等权分位点，取 $\tau_i=(i-0.5)/N$，构造样本 Bellman 目标

$$y_j=r+\gamma(1-d)q_j^-(s',a'),\qquad \mathcal L=\frac1{N^2}\sum_{i,j}\rho_{\tau_i}(y_j-q_i).$$

实际 QR-DQN 使用分位数 Huber 损失；以上为便于推导的 pinball 版本。均值近似为 $N^{-1}\sum_i q_i$，低分位可表示较差结果，但不是模型估计置信下界，也不保证安全。

## 5. 数值算例：相同均值，不同失败分布

教学假设：机器人在同一初态选取两个动作块，A 以0.8概率获得回报10、以0.2概率获得0；B 确定获得8。均值均为8。取 $\tau=0.1$，A 的分位数为0，B 为8。若评估最坏20%回报，A 为0，B 为8。风险中性策略可以无差异，重视低尾的策略则偏向B。该风险偏好可能牺牲高回报机会，不是普适最优原则。

| 回报分布 | 均值 | 10%分位 | 最坏20%均值 |
|---|---:|---:|---:|
| A：0(20%) / 10(80%) | 8 | 0 | 0 |
| B：8(100%) | 8 | 8 | 8 |

更进一步：若单步奖励为1、折扣0.9，A 的下一个分布变为1(20%) / 10(80%)，期望为8.2，10%分位为1。这说明分布式 Bellman 更新移动整个概率律，而不只是均值。

## 6. 工程实现与控制闭环

| 理论变量 | 代码 / 传感器对应 | 单位 |
|---|---|---|
| $s$ | RGB、语言、编码器关节位置 | px、token、rad |
| $A$ | 未来 H 步关节或末端命令 | rad、m |
| $H$ | action chunk 长度 | 控制步 |
| $R$ | 任务及过程奖励 | 自定义回报单位 |
| $q_i$ | critic 分位头 | 回报单位 |
| $\gamma,d$ | 折扣、终止标记 | 无量纲 |

若执行完整 H 步并且没有提前终止，块回报为 $R_H=\sum_{k=0}^{H-1}\gamma^k r_k$，后续折扣为 $\gamma^H$；提前终止时使用实际步数并关闭终止后的 bootstrap。时间限制截断与真正终止必须区分。以下为教学伪代码（固定策略评估，非 OVOGO 实现）：

~~~python
# q, target: [batch, N]; tau: [N]
with torch.no_grad():
    a_next = frozen_policy(s_next)
    target = reward[:, None] + discount[:, None] * (
        1 - terminal[:, None]) * target_critic(s_next, a_next)
q = critic(s, action)
u = target[:, None, :] - q[:, :, None]
loss = (u * (tau[None, :, None] - (u < 0).float())).mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
~~~

控制闭环：当前观测 → VLA 生成候选动作块 → Critic 估计回报分布 → 在独立物理安全约束下选择候选 → 执行短前缀 → 新观测重规划。若训练数据没有覆盖候选动作，低分位也可能错误乐观；应记录 OOD 指标及独立安全回退。训练固定策略时，离线数据不足以直接识别任意新策略的价值，需限制支持集或使用额外假设。

## 7. 近期论文：OVOGO（2026-11-23）

Rongzheng Yang 等，中国科学院计算技术研究所等机构，[原文 v1](https://arxiv.org/html/2611.30477v1)。其 RARC 为每个 ensemble 成员配置两个标量 Q 头和一个类别状态价值头，拟合的是 replay 动作的 Q 值分布，而非经典 QR-DQN 的固定状态动作随机回报分布。利用类别分布熵调节 bootstrap 分位：熵较高时取较低分位，以保持保守性。真实 replay 才参与 TD 传播，合成扰动动作只接受局部排序监督，不赋予虚构的环境回报。冻结 Critic 后，使用当前 flow 策略新生成的候选及组内相对价值更新动作专家。

| 仿真基准（%） | 初始策略 | LWD | OVOGO | 相对 LWD |
|---|---:|---:|---:|---:|
| RoboTwin 2.0 | 60.70 | 67.13 | 68.17 | +1.04 pp |
| DexJoCo | 27.50 | 32.40 | 36.90 | +4.50 pp |
| LIBERO | 71.40 | 75.21 | 78.36 | +3.15 pp |

LIBERO 最强其他对照 RECAP 为76.11%，因此相对最佳对照是 +2.25 pp。仿真每任务100条 rollout 和50条示教；后训练结果为3个种子的均值，OVOGO 标准差依次为1.19、0.98、2.00 pp。UR5e + INSPIRE 手叠块真机：初始9/20，LWD 与 RECAP 均13/20，OVOGO 16/20，即45% → 80%，比最强对照高15 pp。小样本不足以证明普遍显著改善。

消融：RoboTwin 只用回报学习60.97%，只用排序55.90%，完整 RARC 68.17%；LIBERO 对应72.44%、53.26%、78.36%。这支持二者互补，但不能把所有收益归因于分位数本身。LWD 是作者重实现，且不同方法的更新参数量与部署计算不完全相同。原图：[Figure 2 价值景观](https://arxiv.org/html/2611.30477v1/rankq_q_landscape_compact.png)，[完整图表及表1–3](https://arxiv.org/html/2611.30477v1)。原图字节未能核验，故仅提供链接。

## 8. 公平实验设计与常见误区

研究问题：分布式价值学习能否独立改善 VLA 候选排序？设置 A 标量 Critic，B 同骨干分布头取均值，C 同分布头取固定低分位，D 自适应分位，E D 加局部排序。各组使用相同 replay、动作专家、候选数、采样噪声、种子及最大真实交互预算，另做等 GPU-hours 对照。独立执行候选获得真实反馈，测量排序准确率、分位数覆盖率、成功率、最坏任务性能、真实交互次数及延迟。对状态价值的 replay 动作分布与实际回报分布分别检验，不混用覆盖率。

常见误区：低分位不是置信区间；分布熵不是纯认知不确定性；同一物理 episode 中的连续帧并非独立样本；用 Critic 给生成动作打分不等于获得真实奖励；逐步选择低分位不必然优化整条轨迹的风险目标。

## 9. 课后题与学习进度

1. 两个动作均值相同但失败率不同，为什么均值 Critic 无法区别其风险？答：均值丢失了概率律的尾部信息。
2. 回报为0的概率0.3、为10的概率0.7，取20%分位及80%分位。答：0和10。
3. 为什么合成动作不能直接使用原 replay 动作的 TD 标签？答：其真实后继状态和奖励未被观察，错误标签可能通过 bootstrap 放大。

参考：第2节三篇经典文献、第1节两篇热点预印本、第7节 OVOGO 原文（v1）。本讲是第051–060讲周期的第5讲（5/10），下一讲056。核对仓库001–054讲标题，未发现直接重复；部分历史图文恢复不全，无法排除细节重合。

核心收获：价值的均值回答平均能得到多少回报，分布回答可能得到哪些回报；两者都需要有真实经验支撑。
