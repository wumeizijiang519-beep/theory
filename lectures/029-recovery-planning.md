# 第029讲｜长时序任务依赖修复与反事实干预价值

> 历史合订本转录拆分版，来源：[021-030-pdf-transcription.md](../archive/021-030-pdf-transcription.md)。保留现存可提取正文，不是原聊天逐字记录；图表及部分公式可能缺失，未重新核实历史论文信息。

EMBODIED AI / LECTURE 029

第 029 讲 长时序任务依赖修复与反事实干预价值
关键词：PDDL / DAG Causal Link / Recoverability / Intervention Cost

29.1 “操作完成”不等于“前置条件仍然存在”
双臂搭建积木桥时，机械臂可能已经放好支撑块，后来另一只手又把它撞倒。历史日志中的操作完成

标志仍然为真，但当前谓词 stable(left)已经为假。一个只跟踪执行序号的控制器可能继续安装横梁并
导致失败。因此必须将物理世界当前条件与历史执行进度区分，并在复杂任务中使用明确的条件依赖图。

29.2 PDDL/STRIPS 状态和操作模型
设 St 是当前符号谓词集合，操作 a 具有前置条件 Pre(a)、新增集合 Add(a)、删除集合 Del(a)。当

Pre(a) ⊆ St 时，经典确定性状态转移为：

St+1 = (St \Del(a)) ∪ Add(a).

例如 place_beam 需要左右支撑稳定和已经抓住横梁，成功效果新增 ‘beam_installed’ 并删除 ‘hold-
ing_beam’。这是符号模型，不保证物理策略对每个动作都能真实实现这些效果。

29.3 因果支持边与资源边
若 ai 建立谓词 p，随后 aj 依赖 p，可以建立支持边 ai

p−→ aj；共享同一只手或占据同一工作空间的
动作还可能有资源排他边。二者构成任务依赖 DAG。这里的“因果链接”是符号规划里的效果–前提支
持，不代表从观测中识别了结构因果模型。在线监控应分别验证状态可读性、单节点效果和图上的跨步骤
条件保持。

29.4 回归规划：只修复必要的条件
对于当前目标谓词集合 G，对一个不会删除必要目标的操作 a，回归定义为：

Regress(G, a) = (G \ Add(a)) ∪ Pre(a),

Del(a) ∩G = ∅.

给定目标G = {beam_installed}和保留动作 ‘place_beam’，回归目标是 {left_stable, right_stable, holding_beam}。
若当前只有左支撑失稳，修复器可以只恢复该谓词，再继续保留计划。对更长的动作后缀，逆序多次回归，
得到连接回原计划需要满足的前沿条件 Grepair。规划出 ∆P 后仍必须验证 ∆P ⊕ Pkeep 的符号可达性。

29.5 FAIL、PASS、UNRESOLVED 三值判断
视觉只能有限地确认 ‘stable’等谓词；遮挡与接触不确定使二值判断容易误触发。采用 PASS继续、

FAIL 修复、UNRESOLVED 补充观测/安全暂停的三值形式，能够减少把证据不足误作真实失败。该三
值门控区别于上一讲 GP 的训练经验覆盖，不应将两者混为一谈。

具身智能理论学习・2026-11 20

EMBODIED AI / THEORY COLLECTION 021–030

29.6 干预可恢复性的反事实定义
给定状态 st、可选干预 a ∈ {Continue,Recover}，定义：

Qsucc(st, a) = P (剩余预算内完成任务|st, a).

VA(st) =max
a∈A

Qsucc(st, a).

门槛 τ 下可恢复指 VA(st) ≥ τ。在轨迹检查点集合 T 上，“最后可恢复时刻”定义为满足该条件的最大
检查点索引。恢复概率可能随时间非单调，不能默认只要错过某个时间点之后就一定不可恢复。为了估
计每个检查点的恢复概率，可从完全相同的仿真与策略状态分支多次测试。若 K 次中 k 次成功，可用
Beta(k + 1/2,K − k + 1/2) 的保守后验分位数，而非只使用 k/K。这依赖模拟器能够恢复物体速度、接
触状态、RNG 和策略历史缓存。

29.7 误报为什么可能抵消早期预警收益？
若监控器把本来会成功的 episode判为失败并强制重置，将产生重做成本。RESCUE（2026-10-09）

基于反事实分支与停止重置成本研究发现，在某个 OpenVLA-OFT/LIBERO-Plus条件下，盈亏平衡误
报率约 1.01%，实际误报率 7.25%，因此虽然监控器能检测大量失败，平均完成成本反而增加。AUROC
高不等于真实干预收益高。

29.8 LOGIV 的图验证与局部修复
LOGIV: Graph-Verified Execution with Causal Local Repair（2026-10-29）使用 LAMA-

first 产生 PDDL 计划，VAL 验证、依赖 DAG 和多层门控识别条件失效。扰动 RoboTwin V2 任务下，
π0.5 原始成功率 32%，加入完整系统后 60%；AHA-WAM从 60%到 83%。在 π0.5 上移除 Graph Gate
后仅 48%，移除依赖追踪后 52%。部分真机任务提升有限，尤其高精度接触故障不是纯任务图可以修复
的。

29.9 给世界模型验证器的实验方法
构造同一执行检查点的三种干预：继续执行动作块、提前截断并重规划、符号局部修复；在可恢复仿

真状态下配对测试每个选择。区分动作一致性误差 EWM = ∥ẑ− z∥、任务谓词失效与实际干预收益，不假
设误差大就必然值得重规划。建议报告成功率、恢复率、误触发、漏触发、VLM 调用和平均墙时，并单
列重置成本。真机上无法严密复现同一物理状态时需做匹配随机初始条件与足够重复的对照。

29.10 课后思考
题目一（理论）：给定 ‘place_object’ 的 Add 是 ‘object_in_box’、Pre 是 ‘holding_object’ 和
‘box_open’，求目标 ‘object_in_box’ 的回归。
题目二（实验）：如何对同一失稳支撑状态比较 Continue、Local Repair 与 Reset 的反事实结果，并
避免规划额外时间影响不公平？

参考与原图
PDDL；LOGIV Figure 1/3；RESCUE Figure 2/3。

具身智能理论学习・2026-11 21

https://arxiv.org/abs/2610.13516
https://arxiv.org/abs/2610.40016
https://planning.wiki/ref/pddl
https://arxiv.org/html/2610.40016v3
https://arxiv.org/html/2610.13516v1

EMBODIED AI / THEORY COLLECTION 021–030

本讲一句话总结：任务恢复需要保持历史完成与当前物理条件的区分；检测正确、局部修复可行和
反事实干预收益为正，构成三个不同的评价问题。

具身智能理论学习・2026-11 22

EMBODIED AI / THEORY COLLECTION 021–030
