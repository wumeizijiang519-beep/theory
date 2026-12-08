# 第057讲｜运动学树与跨本体动作重定向

2026-12-09 · 灵巧操作 / 图结构学习 / VLA

难度：4/5。前置：第002讲 SE(3)、第003讲 Jacobian、第024讲 SE(3) Flow Matching、第040讲等变性。本讲聚焦手部拓扑约束与形态迁移，不重复刚体群或生成模型的基础推导。

## 1 热点事件 → 理论机制 → 科研启示

TopoDex（arXiv:2612.08770）于2026-12-05 UTC提交，进入12月8日的公开论文列表。作者将手掌运动与手指关节运动分开生成，以共享的21点手部骨架、骨链正运动学和本体专用命令适配器连接人手和机器人手。论文属于预印本，实验结果为作者报告，尚非独立复现。关键问题：共享的是可解释的几何任务目标，还是必须完全相同的电机命令？两者不可混同。

作者原始图： [论文 Figure 2（动作分解）及方法章节](https://arxiv.org/html/2612.08770v1#S3)。

## 2 理论起源与学术谱系

2017年 Kevin M. Lynch（Northwestern）与 Frank C. Park（SNU）共同出版《Modern Robotics》，系统讨论开链运动学和 Jacobian。2016年提交、2017年 ICLR 发表的 GCN 论文由 Thomas N. Kipf 与 Max Welling 共同完成，提供利用邻接结构聚合信息的图学习方法。这两条路线分别提供物理几何和结构化学习工具；TopoDex 是两类思想在灵巧手策略中的结合，不表示存在直接师承。来源见文末，两组共同作者关系可核实。

## 3 运动学树：从关节参数到骨架

设手掌为根节点 $0$，关节或骨骼坐标系为节点 $i$，唯一父节点为 $p(i)$。令 $T_i$ 为世界系下节点位姿，$B_i$ 为父坐标系到关节零位的固定变换，$\xi_i$ 为局部螺旋轴，$q_i$ 为关节变量。以单自由度关节为例：

$$T_0=T_{\rm palm},\qquad T_i=T_{p(i)}B_i\exp(\widehat\xi_i q_i).$$

递归展开时，只有节点祖先链上的关节能够直接影响其位姿。对一个旋转关节 $j$，其世界坐标轴 $\omega_j$ 和轴上一点 $c_j$ 给出末端点 $r_i$ 的导数：

$$\frac{\partial r_i}{\partial q_j}=\begin{cases}\omega_j\times(r_i-c_j),&j\in\mathrm{Anc}(i),\\0,&\text{otherwise}.\end{cases}$$

这里祖先链包含影响该点的关节，若关节恰位于该点则叉积为零。物理上，直接回归独立 XYZ 可能产生可变骨长；通过固定局部骨骼偏移递归计算骨端点则保留刚性骨长，但仍不自动满足碰撞、耦合、接触或力矩限制。

## 4 图结构学习与跨本体 IK

令 $A$ 为骨架树的邻接矩阵，$\widetilde A=A+I$，$\widetilde D$ 为其度矩阵。一个教学版图卷积为：

$$H^{(l+1)}=\sigma(\widetilde D^{-1/2}\widetilde A\widetilde D^{-1/2}H^{(l)}W_l).$$

它使信息首先在相邻节点传播；多层聚合扩大感受野。树编码与跨指交互应分开理解：前者体现真实连接，后者可以通过全局注意力学习对指配合。本式是教学 GCN，不是 TopoDex 的实际 tree attention。

对目标机器人本体 $b$，设 $F_b(q)$ 为关键点 FK，$y$ 为根据目标骨长重建的几何参考。以当前关节 $q_0$ 为起点，线性化 $F_b(q_0+\Delta q)\approx F_b(q_0)+J_b\Delta q$，定义 $e=y-F_b(q_0)$，求解：

$$\min_{\Delta q}\|W^{1/2}(J_b\Delta q-e)\|_2^2+\lambda\|\Delta q\|_2^2.$$

对增量求导并令梯度为零：

$$(J_b^TWJ_b+\lambda I)\Delta q=J_b^TWe.$$

$\lambda>0$ 时无约束解唯一；实际应加入关节范围、步长、碰撞和接触约束。欠驱动手只能在可驱动子空间内匹配几何目标。若 $q=g_b(u)$，命令 Jacobian 为 $J_u=J_b\partial g_b/\partial u$。这解释了为什么共享21点不等于共享21个可独立控制的自由度。

## 5 数值算例：相同关节角，不同手指长度

二维两节手指，$l_1=40$ mm，$l_2=30$ mm，$q_1=30^\circ$、$q_2=60^\circ$，指尖为：

$$r=(l_1\cos q_1+l_2\cos(q_1+q_2),\ l_1\sin q_1+l_2\sin(q_1+q_2)).$$

代入得 $(34.64,50.00)$ mm。另一只手的骨长为30、20 mm，复用相同角度则得到 $(25.98,35.00)$ mm，指尖误差17.32 mm。旧目标离根节点约60.83 mm，超过新手最大伸展50 mm，故任何 IK 都不能精确复现该绝对位置。必须重新设计手掌位姿或采用形态适配参考；不能简单放大电机命令。

| 变量 | 工程接口 | 单位 |
|---|---|---|
| $q$ | 关节编码器 | rad |
| $B_i$ | URDF、标定、骨长 | m / rad |
| $r_i,y$ | 关键点、FK | m |
| $J_b$ | 自动微分或解析 Jacobian | m/rad |
| $u$ | 电机或耦合控制接口 | 依设备 |
| $T_{\rm palm}$ | 手腕位姿估计 | m / 旋转矩阵 |

## 6 算法与闭环

教学方案：视觉与指令编码 → 手掌轨迹预测 → 拓扑条件手指运动预测 → 目标形态 FK → 本体适配与安全检查 → 执行短前缀 → 更新图像、编码器和触觉。训练时共享几何监督，机器人数据提供原生命令监督；真实执行仍须独立安全约束。

```python
# Teaching pseudocode, not hardware-ready
while running:
    obs, q = read_synced_sensors()
    graph = build_hand_graph(q, calibrated_urdf)
    palm = global_policy(obs, graph)
    angles = local_policy(obs, graph, palm)
    desired = fk_tree(palm, angles, target_bones)
    command = adapter(desired, q, embodiment)
    if not feasible(command, q, obs):
        safe_stop()
        break
    execute_checked_prefix(command)
```

学习式适配器可能补偿耦合与执行差异，但不保证物理可行性。部署时检查传感器时间戳、关节限位、速度、碰撞和接触力；低层控制与高层几何参考分开记录。

## 7 最新论文实验：TopoDex

数据来源：原文 Table 1、2、6、Appendix C。以下为作者报告的成功率，pp 为绝对百分点。

| 设置 | StarVLA | TopoDex | 增量 |
|---|---:|---:|---:|
| RoboCasa 仿真 | 56.08% | 68.08% | +12.00 pp |
| DexMimicGen 仿真 | 68.00% | 72.33% | +4.33 pp |
| G1 / BrainCo 真机 | 59.0% | 69.3% | +10.3 pp* |
| G1 / Dex3 真机 | 61.3% | 71.3% | +10.0 pp |
| Tianji / Wuji 真机 | 56.0% | 68.0% | +12.0 pp |

*由显示的舍入值计算，原文报告 +10.2 pp。真机为五类任务宏平均，每子任务50条示教、20次测试，不能当作单一二项比例。RoboCasa 为24任务、每任务50次试验；TopoDex 成功817/1200。作者的消融使用相同数据划分、VLM 初始化和50K训练更新。

| RoboCasa 消融 | 成功率 | 加速度误差 (m/s²) |
|---|---:|---:|
| 去掉树消息传递 | 65.17% | 3.799 |
| 改接观察树边 | 65.92% | 3.769 |
| 直接预测 Cartesian 点 | 66.08% | 3.837 |
| 用 IK 替换 Adapter | 60.92% | — |
| 完整方法 | 68.08% | 3.126 |

直接预测 Cartesian 点反而有稍低的指尖误差（47.172 vs 47.932 mm），但加速度误差更高、成功率更低。因此单帧几何拟合不充分；运动一致性和本体执行适配可能更重要。IK 对照使用相同 Desired predictor，不代表所有 IK 求解器都劣于学习适配器。跨平台结果包含本体专用训练，不等于任意未见机器人零样本迁移。

## 8 科研实验设计

建议研究 Geometry-conditioned Retargeting：A 原生向量策略；B 共享关键点加约束 IK；C 骨链参数化加同一 IK；D C 加拓扑消息传递；E D 加学习式适配器。固定数据、初态、VLM、训练步数、控制频率、执行窗口，并补充等参数量和等 GPU-hours 对照。将随机重连但保持度数的图作为负对照。分别测试已见形态、未见骨长和未见驱动耦合；后两者应报告是否使用目标本体示教。指标：SR、指尖误差 mm、骨长违规率、加速度误差、峰值接触力 N、端到端延迟 ms、目标本体示教数。将闭环执行误差与离线预测误差拆开分析。

## 9 常见误区与课后题

误区：骨架拓扑相同就可复用电机命令；骨长保持就代表动力学可行；关键点误差越低闭环成功率必然越高。

1. 两节手指骨长30和20 mm，能否到达离根60 mm的目标？答：不能，最大伸展50 mm。
2. 若两个手指仅共享手掌根节点，某一指关节对另一指指尖的直接 FK Jacobian 是否为零？答：固定手掌且无机械耦合时为零；物理接触仍可能耦合。
3. 为什么应比较随机重连图？答：控制模型容量和聚合机制，隔离真实拓扑连接的贡献。

## 10 参考文献及进度

- Lynch & Park, Modern Robotics, 2017. https://doi.org/10.1017/9781316661239
- Kipf & Welling, Semi-Supervised Classification with Graph Convolutional Networks, ICLR 2017. https://arxiv.org/abs/1609.02907
- Wang et al., TopoDex, 2026-12-05. https://arxiv.org/abs/2612.08770 ; https://arxiv.org/html/2612.08770v1
- 热点列表（2026-12-08）：https://embodied-ai-radar.com/feed/2026-12-08.html

进度：057 / 第051–060讲周期7/10；下一讲058。已查仓库001–056标题，无直接重复；部分历史转录内容仍可能重合。作者原图提供原文入口，未嵌入未经核验的图像字节。

核心收获：跨本体学习应共享具有物理意义的几何与任务结构，同时保留针对具体机器人驱动约束的命令映射。
