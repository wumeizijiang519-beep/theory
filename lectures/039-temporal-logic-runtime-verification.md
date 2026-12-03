# 第039讲｜机器人时序逻辑与运行时验证：从 LTL、STL 到可约束的 VLA 闭环控制

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 21 日

难度 ★★★★★  预计 25–30 分钟  前置：机器人控制、MPC、Action Chunking、Options、Flow Matching

上一讲介绍了层次强化学习与 Options：怎样把机器人低层动作组织为可以启动、执行、终止的长时序技能。今天继续研究一个经常被忽视的问题：

**机器人完成了任务，是否意味着它执行过程完全符合我们的要求？**

例如双臂机器人要完成插接任务，我们可能同时要求：

- 2 秒内抓住插头；
- 第 2–5 秒完成插入；
- 整个过程中末端与非目标障碍保持至少 2 cm 间隙；
- 接触力始终不超过 20 N。

普通 VLA 可以理解“插入插头”，但语言指令本身未必能精确表达和检查以上所有约束。即使最终插接成功，过程中也可能发生过一次危险碰撞或超限施力。

今天我们学习 **时序逻辑（Temporal Logic）**，尤其是 Signal Temporal Logic（STL）。它把这些要求转化为可计算的数学规范，并能回答两个工程问题：机器人执行得是否合规，以及距离违反要求还有多少裕度。

本讲选用两篇近期论文作为核心案例：


*原对话图组待补。*


**[SPECOLA: A Tool for Specification Driven Robot Evaluation](<https://arxiv.org/abs/2610.35730>)**

2026-10-26 · Cornell University

将 STL 监测接入 LIBERO、RoboCasa 等机器人仿真评测环境，解释普通成功率隐藏了哪些问题。

---


*原对话图组待补。*


**[GraF-VTA: Neuro-Symbolic Trajectory Generation from Vision and Temporal Logic via Graph-Based Fusion](<https://arxiv.org/abs/2611.25589>)**

2026-11-19 · 南开大学等联合研究

将 STL 语法图、视觉特征、历史观测与 Flow Matching 结合，生成满足时序要求的机器人运动轨迹。

---

## 一、理论起源：时序逻辑是谁提出的？属于什么学术派系？

时序逻辑并不直接诞生于机器人学，而是源于计算机程序验证、数理逻辑和实时系统研究。

它的核心思想是：除了判断一个命题当前是否成立，还需要表达某个命题**何时成立、保持多久、是否必须先于另一个事件发生**。

### 1.1 五位值得了解的代表人物

时序逻辑的理论与学术关系网

**Amir Pnueli · 1977**

将时序逻辑系统引入程序与并发系统验证

理论发展、后续共同作者关系

**Oded Maler**

连续信号时序监测

**Dejan Ničković**

STL · 2004 共同作者

---

**Hadas Kress-Gazit**

Cornell · 机器人规范与验证

**Jana Tumová**

KTH · 时序逻辑运动规划

上方 Maler–Ničković 为已确认的 2004 年论文合作；Pnueli 与两人另有 2008 年共同著作。下方 Cornell 与 KTH 是不同的现代机器人研究路线，此图不表示他们与经典理论提出者存在直接师承。

### 1.2 从计算机逻辑发展到机器人物理控制

1. **1977：Amir Pnueli**
   
   论文 [The Temporal Logic of Programs](<https://doi.org/10.1109/SFCS.1977.32>)，将时序推理作为程序正确性验证的重要方法。现代 LTL 的程序验证路线与此紧密相关。
2. **2004：Oded Maler、Dejan Ničković**
   
   论文 [Monitoring Temporal Properties of Continuous Signals](<https://doi.org/10.1007/978-3-540-30206-3_12>)，系统研究连续实值信号上的有界时序性质检测，为 STL 监测提供重要基础。
3. **2009：Georgios Fainekos、George Pappas**
   
   在连续时间信号的时序逻辑鲁棒性方面建立重要定量语义：不只输出满足或违反，还衡量满足的裕度。
4. **2009 至今：Cornell 与 KTH 等机器人形式化方法团队**
   
   研究把高层任务规范转换为可验证的机器人控制器，或者在真实执行中监测与评估复杂时空约束。

### 1.3 现代机器人研究中有什么派系差异？

| 技术路线 | 核心思想 | 代表团队与工作 |
|--------|--------|--------|
| Formal Verification | 对给定行为检查规范是否成立 | Cornell · SPECOLA |
| Formal Synthesis | 从规范出发合成符合要求的策略或控制器 | Cornell · Kress-Gazit |
| STL Trajectory Optimization | 把时序约束放入优化问题 | KTH / MIT / TUM 合作研究 |
| Neuro-Symbolic VLA | 将逻辑规范编码为神经策略的条件 | GraF-VTA、Logic-VLA |

这些是技术路线划分，并不是互相排斥的学术组织。

有两条人物关系值得关注。Hadas Kress-Gazit 在宾夕法尼亚大学完成博士学位，2009 年加入 Cornell，长期研究可验证的高层机器人控制；2026 年 SPECOLA 的另一位作者 Immanuel Ampomah Mensah 与她具有可核实的论文合作关系，但不能仅凭共同署名断言博士师承。

另一条是 Jana Tumová 在 KTH 的时序逻辑规划研究路线。KTH 官方记录确认她与 Joris Verhagen 合作发表过 2024 年连续时间 STL 运动规划研究，两人又共同参与 2026 年 ADMM 时序规划工作。这里可以确认长期共同作者关系。

---

## 二、从实际机器人需求出发：为什么普通成功率不够？

假设一个插接任务进行了 50 次，成功 45 次：

$$
SR=\frac{45}{50}=90\%
$$

这个指标只能说明终局成功情况。

它没有回答：

- 插接过程中是否碰到旁边的器件？
- 是否曾经出现接触力超限？
- 机器人是否在规定期限内完成抓取？
- 最终成功状态是否保持了足够长时间？
- 是否发生过“先插入、后抓取”这样的错误动作顺序？

对于长时序机器人，尤其是涉及接触和安全要求的任务，这些问题不能只交给一个终局二元成功标签。

需要一个能够在轨迹上进行计算的规范语言。

---

## 三、核心理论一：LTL 和 STL 究竟表达什么？

经典 Linear Temporal Logic（LTL）中的几个基本算子非常直观。

| 逻辑算子 | 英文 | 机器人例子 |
|--------|--------|--------|
| $\mathbf F\varphi$ | Eventually | 最终抓住物体 |
| $\mathbf G\varphi$ | Always | 始终不发生碰撞 |
| $\varphi\mathbf U\psi$ | Until | 保持抓取直到抵达放置位置 |
| $\varphi\land\psi$ | And | 抓取完成且安全要求成立 |
| $\neg\varphi$ | Not | 不允许进入危险区域 |

LTL 更常用于离散命题序列。机器人实际控制中还需要时间和连续信号，因此引入 STL。

### 3.1 STL 的关键变化：为算子添加时间区间

例如：

$$
\boxed{
\mathbf F_{[0,2]}\varphi
}
$$

意思是从当前参考时刻开始，在 0–2 秒内至少有一次满足 $\varphi$。

而：

$$
\boxed{
\mathbf G_{[0,5]}\varphi
}
$$

表示在 0–5 秒的全部时间内保持 $\varphi$ 成立。

这里区间单位应当在规范中统一声明，例如秒。底层控制程序通过时间戳，把连续时间区间映射到采样数据。

### 3.2 双臂插接的完整 STL 规范

现在把开头的任务要求形式化：

$$
\boxed{
\begin{aligned}
\Phi={}&
\mathbf F_{[0,2]}(g_{\mathrm{grasp}}>0)\\
&\land\mathbf F_{[2,5]}(g_{\mathrm{insert}}>0)\\
&\land\mathbf G_{[0,5]}(g_{\mathrm{clear}}>0)\\
&\land\mathbf G_{[0,5]}(g_{\mathrm{force}}>0)
\end{aligned}
}
$$

定义四个谓词：

$$
g_{\mathrm{grasp}}
=
\frac{c_{\mathrm{grasp}}-0.8}{0.2}
$$

$$
g_{\mathrm{insert}}
=
\frac{0.01-d_{\mathrm{tip,hole}}}{0.01}
$$

$$
g_{\mathrm{clear}}
=
\frac{d_{\mathrm{obstacle}}-0.02}{0.02}
$$

$$
g_{\mathrm{force}}
=
\frac{20-f_{\mathrm{contact}}}{20}
$$

这里有很重要的工程细节。

$c_{\mathrm{grasp}}$ 来自抓取状态检测器，取值范围为 0–1；$d_{\mathrm{tip,hole}}$ 是插头末端到目标的位移误差，单位 m；$d_{\mathrm{obstacle}}$ 是机械臂到非目标障碍的最小间隙，单位 m；$f_{\mathrm{contact}}$ 是接触力模长，单位 N。

四个谓词经过不同参考尺度归一化后，数值都成为无量纲量，方便组合。

注意：这里只是将物理量映射为规范信号。抓取置信度本身不一定经过概率校准，插入成功也不应仅依赖 1 cm 位置误差，通常还需姿态、插入深度或锁止状态。

5 秒插接任务：哪些要求必须在什么时候满足？

教学自绘的 STL 时间规范图。这里的 2 cm 是非目标障碍间隙，不能用于限制插头与插座之间必要的接触。

### 3.3 一个重要限制：时间窗口并非动作依赖关系的完整表达

上面的公式规定了抓取窗口和插入窗口，但没有保证抓取后的状态始终有效。

例如抓取完成后物体掉落，机器人仍可能因为检测器误差而在某个时刻满足插入位置谓词。

因此对于实际任务，还可以引入“直到达到插入状态之前，需要保持有效持握”等约束：

$$
\boxed{
\varphi_{\mathrm{hold}}
\ \mathbf U_{[0,5]}\
\varphi_{\mathrm{insert}}
}
$$

这个 Until 算子表示，直到插入完成前，持握状态应持续满足；不过该具体表达还需结合最早允许插入的时间和任务终止约定来设计。

STL 提供表达能力，**但规范本身的正确性仍然是工程师的责任**。

---

## 四、核心理论二：STL 为什么不仅判断对错，还能算鲁棒裕度？

普通布尔语义只返回：

$$
\Phi(\tau)\in\{\mathrm{True},\mathrm{False}\}
$$

STL 的定量鲁棒语义进一步给出：

$$
\boxed{
\rho(\Phi,\tau,t)\in\mathbb R
}
$$

其中：

- $\rho>0$：在规范与采样语义下满足要求；
- $\rho<0$：违反要求；
- $\rho=0$：位于规范边界。

这一性质在规范谓词和鲁棒语义定义一致时成立；不同采样和信号插值假设可能影响连续时间结论。

### 4.1 原子谓词的鲁棒性

对于：

$$
g(x)>0
$$

定义：

$$
\boxed{
\rho(g(x)>0,x,t)=g(x_t)
}
$$

例如：

$$
d_{\mathrm{obstacle}}=0.035\ \mathrm m
$$

要求：

$$
d_{\mathrm{obstacle}}>0.02\ \mathrm m
$$

归一化鲁棒度为：

$$
\rho=
\frac{0.035-0.02}{0.02}=0.75
$$

意思是当前测得的间隙比最低要求高出 1.5 cm，相当于 0.75 个参考间隙尺度。

这个量不是概率，更不是 75% 的安全率。

### 4.2 Always 为什么使用最小值？

对于：

$$
\mathbf G_{[a,b]}\varphi
$$

定义：

$$
\boxed{
\rho(\mathbf G_{[a,b]}\varphi,\tau,t)
=
\inf_{t'\in[t+a,t+b]}
\rho(\varphi,\tau,t')
}
$$

也就是找出整个时间窗口中最不符合要求的时刻。

在有限采样轨迹上，通常用 `min()` 实现。

这是因为“始终满足”只要有一个时刻失败，整体就失败。

### 4.3 Eventually 为什么使用最大值？

同理：

$$
\boxed{
\rho(\mathbf F_{[a,b]}\varphi,\tau,t)
=
\sup_{t'\in[t+a,t+b]}
\rho(\varphi,\tau,t')
}
$$

也就是找出时间窗口中最接近或最充分满足要求的时刻。

只要存在一个合格时刻，Eventually 就可以成立。

对于逻辑与：

$$
\boxed{
\rho(\varphi\land\psi)=
\min(\rho(\varphi),\rho(\psi))
}
$$

这三条公式已经足够实现很多机器人工程中的过程规范。

---

## 五、完整数值算例：成功插接为什么仍可能被判违规？

设机器人执行 5 秒任务，记录到如下关键指标：

| 检查项 | 实际观测 | 规范门槛 | 归一化鲁棒度 |
|--------|--------|--------|--------|
| 抓取置信度最大值 | 0.93 | 0.80 | \+0.65 |
| 插头末端最小误差 | 7 mm | 10 mm | \+0.30 |
| 障碍最小间隙 | 28 mm | 20 mm | \+0.40 |
| 接触力最大值 | 18 N | 20 N | \+0.10 |

假设这些极值均发生在对应 STL 的时间窗口内。

那么：

$$
\boxed{
\rho(\Phi)=
\min(0.65,0.30,0.40,0.10)=0.10
}
$$

因此任务满足上述规范，而最紧张的环节是接触力。

这给控制器提供了非常具体的工程信息：下一步应优先改善接触控制，而不是继续压低已经足够小的末端位姿误差。

如果某一次操作中接触力峰值变为 24 N：

$$
\rho_{\mathrm{force}}
=
\frac{20-24}{20}=-0.20
$$

则：

$$
\boxed{\rho(\Phi)=-0.20}
$$

即使插头最终正确插入，整体仍违反了接触力规范。

这正是普通 Success Rate 无法表达的区别。

试一试：改变接触力峰值，观察规范是否通过

实测最大接触力  N

> **Slider**
>
> Current value unavailable.
>
> **Range:** 5 to 35
>
> **Step:** 1

接触力鲁棒度

总体鲁棒度

规范结果

这里只改变最大接触力，其他三个谓词保持数值例子不变。这是规范计算器，不是机器人真实安全认证。

---

## 六、工程实现：把 STL Monitor 接进 VLA Rollout

有了规范之后，怎样让机器人代码真正使用它？

假设底层执行频率为：

$$
f=50\ \mathrm{Hz}
$$

一个 5 秒 Episode 大约记录 251 个采样点（含起点与终点）。

每个采样点至少记录：

```python
sample = {
    "timestamp": 1.24,
    "grasp_confidence": 0.93,
    "tip_hole_distance_m": 0.007,
    "obstacle_clearance_m": 0.028,
    "contact_force_N": 18.0,
}
```

这些量对应不同数据来源。`grasp_confidence` 可来自视觉与夹爪状态判别器；`tip_hole_distance_m` 可以来自物体位姿估计和 FK；`obstacle_clearance_m` 由碰撞几何计算得到；`contact_force_N` 则优先来自力/力矩传感器或经过验证的力估计器。

### 6.1 轨迹级监测示例

```python
import numpy as np

def stl_robustness(log):
    t = np.asarray(log["time_s"])
    grasp = np.asarray(log["grasp_confidence"])
    dist = np.asarray(log["tip_hole_distance_m"])
    clearance = np.asarray(log["obstacle_clearance_m"])
    force = np.asarray(log["contact_force_N"])

    grasp_window = (t >= 0.0) & (t <= 2.0)
    insert_window = (t >= 2.0) & (t <= 5.0)
    full_window = (t >= 0.0) & (t <= 5.0)

    # 确保时间窗口有有效采样
    assert grasp_window.any()
    assert insert_window.any()
    assert full_window.any()

    rho_grasp = np.max(
        (grasp[grasp_window] - 0.8) / 0.2
    )
    rho_insert = np.max(
        (0.01 - dist[insert_window]) / 0.01
    )
    rho_clear = np.min(
        (clearance[full_window] - 0.02) / 0.02
    )
    rho_force = np.min(
        (20.0 - force[full_window]) / 20.0
    )

    return min(
        rho_grasp, rho_insert, rho_clear, rho_force
    )
```

这是一个完整轨迹完成之后的离线鲁棒性计算。

### 6.2 在线监测时要注意什么？

如果机器人当前只执行到了第 1 秒，那么 $\mathbf F_{[2,5]}$ 插入规范还没有到达观察窗口。

此时不能直接断言规范成功或失败。

一个实际的 Runtime Monitor 通常至少需要维护：

- 已经确认满足的要求；
- 已经确认违反的要求；
- 仍需等待未来观测才能判断的要求。

例如，`Always` 规范只要发现一次违规就可以提前报告违反；`Eventually` 在窗口尚未结束、且目标未出现之前，仍处于等待状态。

因此**在线监测中的未决状态，不能等同于失败**。

### 6.3 更容易出错的是时间原点

设插接时限为 Episode 开始后的 5 秒。

机器人执行到第 3 秒时重新调用 VLA。

如果重新规划器错误地把当前时刻当成新起点，再允许：

$$
\mathbf F_{[0,5]}\varphi_{\mathrm{insert}}
$$

它实际上把最晚截止时间从第 5 秒延长到了第 8 秒。

这违反原始任务规范。

正确做法应保留全局时间：

$$
t_{\mathrm{episode}}=3\ \mathrm s
$$

并将剩余截止时间转换为：

$$
5-3=2\ \mathrm s
$$

第 032 讲的异步推理和本讲的时序规范正是在这里衔接：机器人可以反复生成新动作，但不能随意重置任务期限。

---

## 七、最新论文案例一：SPECOLA

2026 年 10 月 26 日 · Immanuel Ampomah Mensah、Hadas Kress-Gazit · Cornell

**[SPECOLA: A Tool for Specification Driven Robot Evaluation](<https://arxiv.org/abs/2610.35730>)**

### 7.1 论文解决的工程问题是什么？

STL 理论已经存在多年，为什么现代机器人 Benchmark 仍然主要报告成功率？

一个实际障碍是，不同仿真器使用不同的状态接口。

LIBERO、RoboCasa、Isaac Lab 等环境各自具有不同的物体、关节、接触力和仿真状态数据结构。

如果每次都要从零编写时序监测代码，会增加很多工程负担。

SPECOLA 的贡献，是设计一个能够发现仿真状态信号、编写规范并嵌入现有 Rollout 的评测工具。

### 7.2 作者原始 Figure 1：从现有 Rollout 接入时序监测

## SPECOLA · 原始 Figure 1

App source (HTML and JavaScript)

![SPECOLA original Figure 1 showing existing evaluation loop, simulator signal discovery, specification writing and checking, and online runtime monitoring with robustness traces](<https://arxiv.org/html/2610.35730v1/system_overview.png>)

作者原始 Figure 1，Mensah &amp; Kress-Gazit，arXiv:2610.35730v1。[查看论文原图](<https://arxiv.org/html/2610.35730v1/system_overview.png>)。

图中流程可以直接对应真实机器人科研工作：

**已有 VLA 评测代码 → 发现可监测的环境变量 → 编写 STL 规范 → 在每一步执行时同步计算鲁棒性 → 汇总结果。**

论文提供 Python API 和 CLI，并报告了九个仿真环境或 Benchmark 的适配器，包括 LIBERO、RoboCasa、Isaac Lab 和 RoboDojo。

代码仓库：

[SPECOLA 官方 GitHub 与接入文档](<https://github.com/specola-eval/specola>)

### 7.3 一个特别有价值的实验：成功状态是否保持住了？

论文在 LIBERO-10 的双杯任务中检查了一个通常被成功率隐藏的问题。

机器人某一时刻将物体放到正确位置，Benchmark 可能宣布成功。但随后的控制动作又可能使目标条件短暂失效。

## SPECOLA · 原始 Figure 7

App source (HTML and JavaScript)

![SPECOLA original Figure 7 demonstrating transient goal violations after initial success in 47 successful OpenVLA-OFT rollouts on the LIBERO two-mug task](<https://arxiv.org/html/2610.35730v1/case_goal_hold.png>)

作者原始 Figure 7。上方显示首次成功后 0、0.5、1 秒时的场景，下方绿色代表目标成立、橙色代表短暂违反。分析对象为 47 条原评测成功的轨迹。

为什么这个实验重要？

普通终局成功判断可能只要求某一瞬间：

$$
\mathbf F_{[0,T]}\varphi_{\mathrm{goal}}
$$

但实际应用可能需要物体稳定保持：

$$
\boxed{
\mathbf F_{[0,T-1]}
\left(
\mathbf G_{[0,1]}
\varphi_{\mathrm{goal}}
\right)
}
$$

它表示任务期间存在某个时刻，从该时刻起目标连续保持至少一秒。

这两种规范并不等价。

对于双臂插接、堆叠、开关操作和精密抓取，区分“曾经达成目标”与“稳定保持目标”尤其有价值。

### 7.4 SPECOLA 的真正实验贡献

论文还有接触力监测案例，发现部分已被原任务判为成功的轨迹仍可能出现超限接触或短时间过大的力峰值。

例如对于一个接触信号 $f_t$，可以分别检查：

$$
\mathbf G(f_t<280)
$$

与：

$$
\mathbf F_{[0,0.5]}(f_t<140)
$$

论文在其接触案例中使用了这类规范。这里的 280 N 和 140 N 是该仿真案例所定义的监测阈值，**不是推荐用于真实精密插接的安全力限值**。

SPECOLA 最有价值的地方，并不是直接提高机器人成功率，而是让不同策略的执行质量得到更细粒度、可重复的衡量。

---

## 八、最新论文案例二：GraF-VTA——让生成式规划器理解逻辑

2026 年 11 月 19 日 · Zezhi Liu、Zhiwei Zheng、Hanqian Luo 等

**[GraF-VTA: Neuro-Symbolic Trajectory Generation from Vision and Temporal Logic via Graph-Based Fusion](<https://arxiv.org/abs/2611.25589>)**

作者机构包括南开大学、中关村学院及香港理工大学。共同作者 Yongchun Fang 是南开大学机器人与自动信息系统研究方向教授，长期从事非线性控制与视觉伺服研究；具体学生间的师承关系不从论文共同署名推断。

这篇论文和 SPECOLA 最大的区别是：SPECOLA **监测已经发生的执行**，GraF-VTA 则尝试**直接生成满足时序规范的未来轨迹**。

### 8.1 STL 怎样输入神经网络？

普通 VLA 输入通常为：

$$
(o_t,l,q_t)
$$

其中 $l$ 是语言指令。

GraF-VTA 引入 STL 规范 $\Phi$，把它解析成语法图：

$$
\mathcal G_\Phi
$$

每个节点可以表示逻辑操作符、时间边界、谓词类型及物体引用。

经过图神经网络得到：

$$
Z_\Phi=
\operatorname{GNN}(\mathcal G_\Phi)
$$

相机图像经过视觉编码器得到：

$$
Z_{\mathrm{vis}}=
E_{\mathrm{vis}}(\mathcal B_t)
$$

其中 $\mathcal B_t$ 还包含有限的历史观测。

随后使用双向 Cross-Attention，将逻辑节点与视觉物体特征建立关联。

### 8.2 方法流程

GraF-VTA · 根据论文方法绘制的教学结构图

**STL 规范**

时序逻辑语法图 / 可选 DFA

**视觉与状态**

多视角图像 / 历史观测 / 本体

**双向 Logic–Vision Cross-Attention**

**Conditional Flow Matching / Temporal U-Net**

生成满足目标规范的候选轨迹

**执行动作前缀 → 更新相机观测 → 重新规划**

教学自绘；与作者原始 Figure 1 的模块原理一致，但并非原图。[查看论文原始 Figure 1 与 Figure 2](<https://arxiv.org/abs/2611.25589>)。

### 8.3 Flow Matching 在这里具体做什么？

设示教动作或轨迹表示为：

$$
X_1
$$

随机初始噪声为：

$$
X_0\sim\mathcal N(0,I)
$$

Flow 时间变量记作 $s$，以免与机器人物理时间 $t$ 混淆：

$$
\boxed{
X_s=(1-s)X_0+sX_1
}
$$

模型训练损失为：

$$
\boxed{
\mathcal L_{\mathrm{FM}}
=
\mathbb E
\left[
\left\|
v_\theta(X_s,s,c_t)
-
(X_1-X_0)
\right\|^2
\right]
}
$$

其中 $c_t$ 综合了逻辑图、视觉历史和机器人本体信息。

部署时从噪声开始积分，得到当前规范条件下的候选轨迹，再执行前缀并重新观测。

这与普通 Flow VLA 最关键的不同是，条件中不仅有“我要完成什么任务”，还包含“这个任务必须符合怎样的时间、顺序和对象关系”。

### 8.4 为什么还要历史观测？

仅凭当前图像，机器人可能不知道某个子任务是否已经完成。

例如同一只杯子当前位置相似，但过去是否已经被清洗，可能决定下一步是再次清洗还是收纳。

GraF-VTA 通过 Temporal Pyramid 对近期图像保留较高分辨率，对较早图像进行压缩，减少视觉 Token 成本。

这不等于无限长期记忆，而是有限长度的历史条件输入。

### 8.5 实验：具体提高了多少？

论文在五类仿真环境上评估，包括 Linear、Dubins、PointMaze、AntMaze 和 Franka Panda。

在 Panda 上，作者进行相同优化更新预算的观测记忆消融：

Panda · Success\@256



| method | 至少一条候选满足 STL 的任务比例 |
| --- | --- |
| 无历史记忆 | 53.91% |
| 普通双帧记忆 | 61.72% |
| 金字塔记忆 | 62.5% |



数据来自 GraF-VTA Table 1。每任务采样最多 256 条候选，报告至少一条满足规范的任务比例；不是单条轨迹的成功率，也不是真机成功率。

与无记忆版本相比，金字塔记忆的 Success\@256 提高：

$$
62.50-53.91=8.59\ \text{pp}
$$

但如果比较金字塔记忆与普通双帧记忆：

$$
62.50-61.72=0.78\ \text{pp}
$$

说明在这组实验中，历史信息的主要收益更明显，而金字塔压缩相对普通历史编码的额外成功率收益较小。

### 8.6 闭环 Dubins 对照

Dubins · 闭环 Success\@1024

| 方法 | 成功率 |
|--------|--------|
| S-MSP（适配版） | 12.50% |
| Logic-VLA（适配版） | 27.34% |
| GraF-VTA | **64.06%** |

相同候选数量 $K=1024$ 下的论文对照，基于 Dubins 仿真环境，而不是双臂真机。

这里一定要明确两个边界。

首先，Success\@1024 是大候选预算下的覆盖指标，不能当作在线只生成一条轨迹就取得了 64.06% 成功率。

其次，这些系统架构和训练方式不同，因此 GraF-VTA 与其他两种方法的差距，并不能全部归因于某一个 Cross-Attention 或 Memory 模块。

论文最有说服力的部分，仍是其内部的记忆消融、视觉视角消融和逻辑结构分析。作者也报告在 AntMaze 上，方法未普遍领先。

---

## 九、一个重要延伸：STL 能不能直接指导优化？

前面看到 STL 提供一个标量：

$$
\rho(\Phi,\tau)
$$

那么似乎可以直接优化：

$$
\boxed{
\max_{A_{0:H-1}}
\rho(\Phi,\tau(A))
}
$$

但实际存在困难。

STL 的鲁棒性通常由 `min`、`max` 等操作构成，在多项指标交替成为最坏约束时会出现非光滑点。

例如两个规范裕度分别为：

$$
\rho_1(A),\qquad\rho_2(A)
$$

总体鲁棒性：

$$
\rho(A)=\min(\rho_1(A),\rho_2(A))
$$

优化器可能一直只看到当前最差的那一个约束的梯度，难以兼顾其他即将违反的约束。

### 9.1 可微近似

一种常见做法是 Soft-Min：

$$
\boxed{
\operatorname{softmin}_\tau(x_1,\ldots,x_n)
=
-\tau\log
\sum_i e^{-x_i/\tau}
}
$$

其中 $\tau>0$ 是平滑温度。

温度较小时，它接近：

$$
\min_i x_i
$$

但是近似值会有偏差，并不自动保证 STL 的原始严格满足性。

因此，工程中可以让优化器使用平滑目标产生候选动作，但最终仍需通过原始 STL Monitor 重新计算真正的规范鲁棒性。

### 9.2 新研究：ADMM 轨迹优化

2026 年 9 月的 [Fast and Robust Temporal Logic Planning via ADMM-based Trajectory Optimization](<https://arxiv.org/abs/2609.23037>) 由 Lukas Pries、Joris Verhagen、Jana Tumová、Markus Ryll、Zachary Manchester 等合作完成。

作者将平滑运动轨迹优化与离散逻辑可行性处理分开，再使用 ADMM 交替求解，并利用图上的路径问题处理部分规范约束。论文报告在其离散时间和连续时间逻辑规划 Benchmark 中，平均相对已有对照取得约 4.7 倍加速。

这一研究说明 STL 有两个不同的工程入口：可以像 SPECOLA 一样负责监测，也可以直接成为轨迹优化的规范。

---

## 十、实际部署的重要边界：离散采样不代表连续安全

假设机器人以 50 Hz 控制：

$$
\Delta t=0.02\ \mathrm s
$$

Monitor 每 20 ms 读取一次障碍距离。

即使所有采样时刻都满足：

$$
d_{\mathrm{obstacle}}\geq0.02\ \mathrm m
$$

也不意味着两次采样之间一定没有违反约束。

如果机器人在两帧之间快速靠近障碍，可能短时间穿过危险间隙后又离开。

### 10.1 如何估计采样之间的误差？

假设距离信号关于时间满足 Lipschitz 条件：

$$
|d(t_1)-d(t_2)|\leq L|t_1-t_2|
$$

并且采样是等间隔的、覆盖完整区间。

则连续时间的最小距离下界为：

$$
\boxed{
\min_t d(t)
\geq
\min_k d(t_k)-\frac{L\Delta t}{2}
}
$$

如果：

$$
L=0.1\ \mathrm{m/s}
$$

$$
\Delta t=0.02\ \mathrm s
$$

则最多需要考虑：

$$
\frac{0.1\times0.02}{2}
=0.001\ \mathrm m
$$

也就是 1 mm 的采样间隔误差界。

但这只有在 $L$ 是有效的已知上界时才成立。

若距离测量还存在至多 2 mm 的有界误差，那么可以使用更加保守的下界：

$$
d_{\mathrm{true,min}}
\geq
d_{\mathrm{measured,min}}
-0.001-0.002
$$

这比仅观察一组离散时间戳更严谨。

但对于 RGB 感知得到的非精确距离或接触力估计，很难直接获得可靠的统一误差上界。因此，实际安全保证仍需要独立的传感器、物理限位和底层控制约束，而不能仅靠 STL 监测数值。

---

## 十一、与之前课程的联系：STL、CBF、Options 应该如何分工？

| 技术 | 主要回答 | 最适合负责的层级 |
|--------|--------|--------|
| Options / HRL | 当前应该执行哪种技能？ | 高层任务与技能调度 |
| STL | 整个过程应满足什么顺序、期限和约束？ | 任务规范与执行监测 |
| CBF | 当前控制动作是否会破坏安全约束？ | 高频底层安全过滤 |
| VLA / WAM | 如何生成或预测具体动作？ | 动作策略与预测模型 |
| Memory | 哪些过去事件会影响下一步？ | 历史状态维护 |

举一个实际系统组合。

高层规划器选择“抓取插头” Option。STL 规定抓取必须在 2 秒内完成。VLA 生成抓取动作块。CBF 或其他安全控制器约束机械臂与障碍的距离。执行完成后，STL Monitor 判断是否及时抓取成功，再决定是否允许切换到下一 Option。

需要特别区分：**STL Monitor 能发现违反要求，不等于它一定能在违反之前阻止动作**。只有与预测控制、可验证的安全过滤或其他可执行约束求解器结合，才能进一步谈预防式控制。

---

## 十二、科研实验设计：怎样验证 STL 对长时序 VLA 的价值？

可以在同一份冻结 VLA 或 $\pi_{0.5}$ checkpoint 上构建六组对照。

| 组别 | 方法 | 主要检验 |
|--------|--------|--------|
| A | 原始 VLA | 终局成功率 |
| B | A + STL Monitor | 能否揭示原成功率隐藏的违规 |
| C | A + 失败时重规划 | 普通反馈收益 |
| D | C + STL 状态反馈 | 时序规范是否改善重规划决策 |
| E | STL-conditioned Action Generation | 逻辑条件化生成的独立收益 |
| F | E + 底层安全过滤 | 生成约束与执行安全的互补性 |

实验重点不只是比较成功率，还要记录：

- 原始任务成功率和 STL 满足率；
- 任务完成后的稳定保持时间；
- Deadline Violation Rate；
- 最小障碍间隙与最大接触力；
- 鲁棒性均值、最差分位数和违规类型；
- 重规划次数、推理耗时与控制延迟；
- 任务难度、候选数量及优化 GPU 预算。

### 最有价值的消融：同样成功率，不同执行质量

假设两个策略在 50 个 Episode 中都成功 40 次：

$$
SR_A=SR_B=80\%
$$

但 A 有 10 次超限接触，B 只有 2 次。

如果仍然只报告 80% 成功率，就完全看不到二者在接触控制质量上的差别。

因此建议同时绘制成功率–鲁棒裕度曲线，并报告成功轨迹中仍存在规范违规的比例。

对于 GraF-VTA 风格方法，还应设置相同 $K$ 候选预算和相同视觉输入，分别拆除 STL 条件、历史记忆与闭环重规划模块，避免将三项收益混在一起。

---

## 十三、常见误区

**误区一：STL 通过就说明真实机器人绝对安全。** STL 的判断建立在规范正确、状态测量准确及时间语义一致的条件上。

**误区二：鲁棒度 0.5 代表 50% 的成功概率。** 它只是某种规范距离或满足裕度。

**误区三：STL 只适用于导航。** 只要能够构造时间变化的物理信号，就可以监测抓取、插接、堆叠、力控制与双臂协作。

**误区四：VLA 能理解语言，就不需要形式化规范。** 语言擅长表达语义意图，但在明确时限、精确阈值和复杂动作顺序上，符号规范更容易检查。

**误区五：增加 STL 约束一定提升任务成功率。** 更多约束也可能收缩可行动作集合、增加规划难度，甚至令原任务在当前能力和时间预算下不可行。

**误区六：闭环重规划可以重新开始计算 Deadline。** 原始规范中的时间原点必须得到保留，除非任务定义本身明确允许重新计时。

---

## 十四、课后思考题

**题目 1：计算时序鲁棒度**

一条插接轨迹的四项规范鲁棒度为：

$$
[0.7,\ 0.35,\ 0.2,\ -0.1]
$$

请计算整体合取规范的鲁棒度，并解释机器人是否满足规范。

进一步说明，若最后一项接触力违规仅发生在两个采样点之间，普通离散 Monitor 为什么可能漏检？

**题目 2：设计双臂装配规范**

某机器人任务为“抓取左侧工件 → 右臂固定底座 → 左臂完成插入”。

请使用 $\mathbf F$、$\mathbf G$、$\mathbf U$ 构造尽可能合理的时序要求，分别说明需要哪些传感器或状态估计器来计算每一个原子谓词。

**题目 3：科研应用**

你有一个冻结 VLA、JEPA 世界模型和动作块重规划机制。

现在希望在不更新 VLA 主干的情况下，让系统满足一组带 Deadline 的 STL 规范。请分别设计“只用于执行监测”和“用于候选动作筛选”两种方法，并讨论世界模型预测误差会如何影响 STL 鲁棒性的可信度。

---

## 十五、参考文献

1. Pnueli, A. *The Temporal Logic of Programs*\. FOCS, 1977. [经典论文](<https://doi.org/10.1109/SFCS.1977.32>)
2. Maler, O. &amp; Nickovic, D. *Monitoring Temporal Properties of Continuous Signals*\. FORMATS, 2004. [连续信号时序逻辑基础](<https://doi.org/10.1007/978-3-540-30206-3_12>)
3. Fainekos, G. &amp; Pappas, G. *Robustness of Temporal Logic Specifications for Continuous-Time Signals*\. TCS, 2009. [STL 鲁棒性理论](<https://doi.org/10.1016/j.tcs.2009.06.021>)
4. Kress-Gazit, H. 等相关研究，[Cornell 官方研究者主页与可验证机器人研究路线](<https://www.duffield.cornell.edu/people/hadas-kress-gazit/>)。
5. Tumová, J., Verhagen, J. &amp; Vahs, M. *Temporal Logics and Formal Synthesis for Robot Planning and Control*\. 2026. [机器人时序逻辑理论综述](<https://arxiv.org/abs/2606.21438>)
6. Mensah, I. A. &amp; Kress-Gazit, H. *SPECOLA: A Tool for Specification Driven Robot Evaluation*\. 2026-10-26. [论文与原始图表](<https://arxiv.org/abs/2610.35730>)
7. Liu, Z. et al. *GraF-VTA: Neuro-Symbolic Trajectory Generation from Vision and Temporal Logic via Graph-Based Fusion*\. 2026-11-19. [最新论文](<https://arxiv.org/abs/2611.25589>)
8. Pries, L. et al. *Fast and Robust Temporal Logic Planning via ADMM-based Trajectory Optimization*\. 2026-09-19. [可优化时序规范的近期研究](<https://arxiv.org/abs/2609.23037>)

---

**一句话总结：** STL 把机器人任务从“最终做成了什么”进一步扩展到“什么时间完成、按照什么顺序完成、过程中始终遵守哪些要求”，既能为 VLA 提供更精细的执行评测，也可以与 Flow Matching、MPC 和安全控制结合，构建可监测、可约束的长时序机器人系统。
