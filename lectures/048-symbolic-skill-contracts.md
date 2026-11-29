# 第048讲｜符号技能契约：STRIPS、PDDL 与闭环任务规划

2026-11-30 · 难度 ★★★★☆ · 前置：POMDP、动作块、层级强化学习。

**核心问题：** 为什么能正确抓取物体的 VLA，仍可能在长时序任务中选择错误的动作？今天从离散逻辑的前置条件、效果和在线验证出发，研究如何把可复用的运动策略组成可靠的任务执行系统。

## 1. 热点事件 → 理论机制 → 科研启示

2026-11-24，Purdue University 团队发布预印本 Atomic Policy（[论文](https://arxiv.org/html/2611.32813v1)，[项目](https://aaronzkd.github.io/atomic-policy/)）。该工作用 VLM 估计符号状态与目标，以 PDDL 求解技能顺序，再用空间指点或阶段语言驱动动作策略，并通过执行检查决定继续、切换或重规划。热点是任务级 Agent 与运动级学习策略的协同，而非证明 Agent 必然优于 VLA。值得研究的是：能否让技能的前置条件和终止条件从经验中学习，并为状态识别的不确定性提供校准？

[作者原始 Figure 2（架构图）](https://arxiv.org/html/2611.32813v1/architecture-v6.png)。本文下方的流程为教学自绘，不冒充论文原图。

## 2. 学术谱系

| 人物 | 可核实的贡献与关系 |
|---|---|
| Drew McDermott | 主持 AIPS-98 规划竞赛委员会，与 Ghallab 等共同定义 PDDL（1998）。 |
| Caelan Reed Garrett | 与 Tomás Lozano-Pérez、Leslie Pack Kaelbling 合作发表 PDDLStream（ICAPS 2020）。 |
| Tomás Lozano-Pérez | MIT 团队共同作者，连接符号搜索与几何、碰撞约束。 |
| Leslie Pack Kaelbling | MIT 团队共同作者，推进任务与运动规划的统一。 |

这是文献可核实的合作链路，不推断导师关系。STRIPS 源于 1971 年的经典规划；1998 年 PDDL 使领域描述标准化；PDDLStream（2020）把连续参数采样器接入离散搜索。现代学习技能可以替代部分手工运动原语，但不能消除状态与约束建模问题。

## 3. 数学核心：技能不是一条动作，而是一份契约

设谓词全集为 $\mathcal F$，符号状态 $s\subseteq\mathcal F$ 是当前为真的谓词集合。一个 STRIPS 技能算子 $k$ 具有正前置条件 $P_k$、添加效果 $E_k^+$ 和删除效果 $E_k^-$。

$$
k\text{ applicable at }s\iff P_k\subseteq s.
$$

满足前置条件时，确定性符号转移定义为

$$
T_k(s)=(s\setminus E_k^-)\cup E_k^+.
$$

例如开抽屉需要握住把手，执行后添加 open，删除 closed。给定目标谓词集合 $G$ 和初始状态 $s_0$，规划器寻找技能序列 $k_{1:K}$，使每步均满足前置条件且 $G\subseteq s_K$。一个最短代价形式为

$$
\min_{k_{1:K}}\sum_{i=1}^{K}c(k_i),\quad
s_i=T_{k_i}(s_{i-1}),\quad P_{k_i}\subseteq s_{i-1}.
$$

令真实物理状态为 $x_t$、观测为 $o_t$，感知器给出 $\hat s_t=g(o_t)$。执行技能的低层策略 $\pi_k(a_t\mid o_t,u_k)$ 受目标参数 $u_k$ 条件控制。由于真实动力学和观测并不确定，实际执行后通常不能保证 $\hat s_{t+\tau}=T_k(\hat s_t)$。

关键改动：把预期效果当作待验证假设，而不是直接写入事实状态。可定义完成事件的置信度

$$
p_k=\Pr(E_k^+\subseteq s_{t+\tau},\ E_k^-\cap s_{t+\tau}=\varnothing\mid o_{0:t+\tau}).
$$

只有当置信度超过校准阈值、且相关物理安全约束满足，才允许进入下一阶段。这是教学扩展，不是 Atomic Policy 原文的概率算法。

若连续几何参数 $\theta_i$（抓取位姿、路径等）也需要求解，则需增加约束 $C_i(x,\theta_i)\leq 0$。这就是任务与运动规划（TAMP）的核心区别：符号合法不代表几何可行。PDDL 本身也不是运动控制器。

## 4. 机器人算例与变量映射

任务：打开抽屉、抓取蓝方块、放入抽屉、关闭抽屉。为便于演算，将释放把手等操作包含在开关抽屉技能中。

| 状态/变量 | 工程含义 |
|---|---|
| open / holding / inside | 布尔谓词；由视觉、夹爪状态及传感器融合估计 |
| $q$ | 关节编码器，rad |
| $d$ | 抽屉开度，m；可用深度或位姿估计 |
| $u_k$ | 像素目标（px）或三维目标（m），不可直接混用 |
| $\tau$ | 技能执行时间，s；控制周期由底层控制器决定 |

假设开度要求 $d\geq0.12$ m，测得 $0.09$ m，则差 $0.03$ m，不能将 open 写入状态。这里的阈值为教学假设，并非安全认证参数。若夹爪仍握住把手，就需要继续开或安全恢复，而不是直接抓方块。

在四阶段条件成功率分别为 0.9、0.95、0.9、0.95 的教学例中，不重试的整体成功率为 $0.9\times0.95\times0.9\times0.95=0.731025$，即 73.1%。这是条件概率链式法则，不要求独立性；若这些数只是无条件成功率，则不能直接相乘。允许重试一次且两次失败独立时，0.9 的阶段成功率可变为 0.99；实际重复失败往往相关，必须实测。

## 5. 算法与控制闭环

教学流程：传感器 → 谓词估计 → PDDL 搜索 → 阶段目标 → VLA/DP → 安全控制器 → 机器人 → 重新观测 → 检查与重规划。

~~~python
# Pseudocode: task-level loop, not real robot safety software
state = estimate(observe())
plan = solve(domain, state, goal)
while not goal_verified(state) and budget_ok():
    if not plan or not preconditions_hold(plan[0], state):
        plan = solve(domain, state, goal)
        if not plan:
            safe_stop()
            break
    skill = plan[0]
    outcome = run_skill_with_safety_limits(skill)
    state = estimate(observe())
    if outcome == "unsafe":
        safe_stop()
        break
    if effects_verified(skill, state):
        plan.pop(0)
    elif outcome in ("timeout", "failed"):
        plan = solve(domain, state, goal)
    # Otherwise continue the current phase, within its budget.
~~~

任务级检查可以低频运行，但关节限位、速度/力限制、碰撞监测和急停应由独立的低层安全回路处理。不要用 VLM 代替硬实时控制器。实际系统还应限制累计重试次数，并记录估计、动作与反馈的时间戳。

## 6. 前沿论文：Atomic Policy（2026-11-24）

以下为作者在预印本 v1 表 1、3、4 报告的数据，非独立复现。pp 表示百分点。

| 仿真比较 | Baseline | 改进 | 差值 |
|---|---:|---:|---:|
| Push 5 Blocks：最佳端到端 vs Atomic + DP/CLIP | 8.0% | 78.7% | +70.7 pp |
| Tabletop：最佳端到端 vs Atomic + DP/CLIP | 40.0% | 64.0% | +24.0 pp |
| Tabletop：无重规划 vs 完整方法 | 17.8% | 64.0% | +46.2 pp |
| Tabletop：端到端 π0.5 vs π0.5 + atomic | 40.0% | 16.3% | −23.7 pp |

前两行同时改变了多项设计，不能把差值全归因于 PDDL。第三行保留 checker 的阶段切换，专门检验恢复式重规划；第四行说明阶段提示不保证收益。

真机 OOD Crossword 中，端到端 π0.5 为 0/10，Atomic + π0.5 为 4/10；OOD Multi-drawer 则由 8/10 降至 5/10。每种方法每任务每条件仅 10 次试验，不能泛化成所有操作任务的结论。作者的领域、技能与检查提示依赖人工设计，也需要阶段标注，VLM 查询会带来额外延迟。

## 7. 科研实验设计（教学建议）

固定训练数据、策略 checkpoint、动作频率、任务初始状态、扰动种子、最大执行时间和查询预算。比较 A：端到端整任务；B：固定阶段序列；C：PDDL 初始规划与阶段检查、不重规划；D：C 加重规划；E：D 加几何可行性检查。B–E 尽可能复用相同的技能模型；若 A 的训练标签不同，明确它是系统级而非单因素对照。另做 oracle 谓词与估计谓词对照，区分感知错误和技能错误。

每任务建议至少 50 次仿真评估、多个随机种子；真机先在低速和安全约束下测试。记录总体成功率、阶段条件成功率、错误切换/漏切换、恢复成功率、模型查询次数、端到端延迟与碰撞事件。报告配对置信区间，不只报告最优种子。

## 8. 常见误区与课后题

误区：PDDL 合法即物理可行；把规划器预测的效果直接当作观测；用无限重试掩盖模型失败；仅用不同训练模型对照就宣称重规划有效。

课后题：① 开度未达到阈值，为什么不能切换到抓取技能？② 如何让两个视觉相同但历史不同的抽屉状态具有不同谓词信念？③ 如何设计对照实验隔离空间指点和重规划？参考答案：① 前置条件未证实；② 维护带不确定性的历史状态或主动感知；③ 固定策略与数据，交叉开关指点和重规划，并对齐预算。

## 9. 参考文献与学习进度

- McDermott et al. PDDL (1998)：[IPC 文献目录](https://ipc08.icaps-conference.org/deterministic/PddlResources.html)。
- Garrett, Lozano-Pérez, Kaelbling. PDDLStream, ICAPS 2020：[论文与代码](https://github.com/caelan/pddlstream)。
- Garrett et al. Integrated Task and Motion Planning (2020)：[综述](https://arxiv.org/abs/2010.01083)。
- Zhang et al. Atomic Policy (2026)：[预印本 v1](https://arxiv.org/html/2611.32813v1)（Fig. 2、Tables 1/3/4）。

第048讲完成。本讲聚焦离散符号转移与执行契约，而非重复 POMDP、动作块或层级 RL 的基本推导。下一讲编号049；完整历史标题仍有缺口，因此无法绝对保证与所有早期讲次无交集。

**一句话总结：** 规划给出应该发生什么，策略负责如何执行，验证决定实际上发生了什么。
