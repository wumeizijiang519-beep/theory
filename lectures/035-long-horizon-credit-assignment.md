# 第035讲｜长时序 VLA 的信用分配：从 TD Learning、势函数奖励到跨轨迹物理关系图与世界模型回溯

> 历史讲义，由原对话正文恢复。交互图以原始数据表呈现。原对话图组和未能解析的内联引文有待补查，历史论述及数据未逐条复核。

2026 年 11 月 17 日

难度 ★★★★★  建议学习 25–30 分钟  前置：Bellman 方程、Policy Gradient、GRPO、Action Chunking、World Model

前几讲讨论了机器人如何适应未知动力学、预测不利未来以及及时重规划。今天研究强化学习中一个更基础、也更难的问题：

**机器人最终失败了，究竟应该惩罚哪一个动作？**

假设双臂机器人执行三个动作块：先成功抓住物体，再成功搬运到目标上方，最后因为姿态偏差而插入失败。

如果只给整条轨迹一个失败奖励 $R=0$，传统 Outcome-based RL 可能降低三个动作块的概率，连原本正确的抓取和搬运也受到惩罚。

这就是 Credit Assignment（信用分配，也常译作功劳分配）问题。

本讲将沿着两条理论路线展开：

第一条是从奖励预测误差、价值函数与势函数出发，利用不同时间的成功概率变化评估局部动作。第二条是利用世界模型回到过去的决策点，比较同一状态下不同动作造成的真实或模拟后果。

本讲最新论文 · 2026 年 9–10 月


*原对话图组待补。*


**[PRICE the Action Chunks](<https://arxiv.org/abs/2609.38890>)**

2026-09-30 · 复旦大学、北航、清华及企业联合团队

不训练额外 Critic，利用不同轨迹中的物理状态对应关系，为动作块估计局部信用。

---


*原对话图组待补。*


**[Rollback: Experience Backtracking in World Models for Policy Improvement](<https://arxiv.org/abs/2610.36068>)**

2026-10-26 · 智元机器人等团队

使用世界模型回滚到关键决策点，比较不同动作分支，再将比较结果转化为动作级监督。

---

## 一、理论起源：是谁提出信用分配，属于什么学术派系？

信用分配不是 VLA 时代才出现的问题。它贯穿了强化学习从早期预测方法到现代机器人策略优化的发展。

在理解 2026 年的研究前，需要先区分三个贡献：**时间差分学习的奠基、势函数奖励的理论形式化，以及动作级优势估计的深度强化学习实践。**

### 1.1 学术发展时间线

1. **1983–1988：Andrew Barto / Richard Sutton**
   
   UMass Amherst · 强化学习基础学派
   
   从奖励驱动的自适应控制走向 Temporal-Difference Learning。1988 年 Sutton 系统分析如何通过相邻价值预测的差异进行学习。
2. **1999：Andrew Ng / Daishi Harada / Stuart Russell**
   
   UC Berkeley · Reward Shaping 理论
   
   在 ICML 论文中证明了势函数形式的奖励变换为何能在适用条件下保持最优策略不变。
3. **2015：John Schulman 等人**
   
   深度强化学习 / Policy Optimization 路线
   
   提出 Generalized Advantage Estimation（GAE），将 TD 误差的多步累积用于降低策略梯度方差，并控制偏差与方差之间的权衡。
4. **2019：Jose Arjona-Medina / Sepp Hochreiter 等人**
   
   JKU Linz · RUDDER 奖励重分配路线
   
   将延迟奖励重新分配给对最终结果有贡献的早期决策，尽量减少剩余的延迟奖励学习负担。
5. **2026：PRICE / Rollback**
   
   VLA 后训练 · 物理关系与反事实世界模型
   
   将细粒度信用估计推进到机器人 Action Chunk，分别使用跨轨迹对应关系和世界模型分支比较提供监督。

### 1.2 重点人物关系网：哪些是可证实的师承？

本讲核心学术关系

![原讲义教学示意图 1](assets/035/diagram-1.svg)

根据 UMass Amherst、Berkeley 博士论文档案及 ICML 1999 原论文整理。蓝/绿色连线表示已确认的师生关系；底部表示共同署名，不暗示 Russell 是 Ng 的博士导师。

这里尤其值得记住两个学术事实。

**Barto 与 Sutton 确实具有博士师生关系。** Sutton 于 1984 年获得 UMass Amherst 博士学位，Barto 是其导师。两人在早期强化学习理论和算法上长期合作，并共同获得 2024 年 ACM 图灵奖（于 2025 年公布）。

**Andrew Ng 的博士导师是 Michael I. Jordan。** Ng 与 Harada、Russell 合作完成了 1999 年的势函数奖励论文；Ng 的 Berkeley 博士论文也明确以 *Shaping and Policy Search in Reinforcement Learning* 为题。

### 1.3 今天具身强化学习形成了哪些方法路线？

| 学术路线 | 核心思想 | 典型研究 |
|--------|--------|--------|
| TD / Actor-Critic | 从价值预测误差传播长期收益 | Sutton、GAE |
| Reward Shaping | 利用状态势函数提供更密集的学习信号 | Ng–Harada–Russell |
| Return Redistribution | 识别对最终奖励有贡献的历史步骤 | RUDDER |
| 物理关系图 | 跨轨迹对应状态提供局部成功概率估计 | PRICE |
| 世界模型反事实 | 从同一决策点测试不同动作后果 | Rollback |

这些是根据方法思想划分的技术谱系，不应把它们当成互相排斥的学术组织，也不意味着近期论文作者分别具有与经典研究者的直接师承关系。

---

## 二、问题形式化：为什么终局奖励不够？

设机器人在一个长时序任务中执行 $T$ 个 Action Chunk：

$$
\tau=(s_0,A_0,s_1,A_1,\ldots,s_T)
$$

其中：

$$
A_t=[a_{t,1},\ldots,a_{t,H}]
$$

$H$ 是每个动作块的低层控制步数。

任务只在结束时返回：

$$
Y(\tau)\in\{0,1\}
$$

其中 1 表示成功，0 表示失败。

希望优化：

$$
\boxed{
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[Y(\tau)]
}
$$

Policy Gradient 的似然比形式为：

$$
\boxed{
\nabla_\theta J
=
\mathbb E_\pi
\left[
\sum_{t=0}^{T-1}
\nabla_\theta\log\pi_\theta(A_t\mid h_t)
Y(\tau)
\right]
}
$$

其中 $h_t$ 是策略实际使用的观测与历史信息。

数学上，所有动作共享一个终局收益并非错误。只要条件满足，这仍是有效的策略梯度估计。

**问题是方差和信用分辨率。** 哪一个动作真正产生了有利变化，没有被显式告诉学习器。

### 2.1 GRPO 如何处理终局结果？

Outcome-based GRPO 从同一初始任务条件生成 $K$ 条轨迹：

$$
Y_1,\ldots,Y_K
$$

然后计算组内归一化优势：

$$
\boxed{
\hat A_i^{\mathrm{GRPO}}
=
\frac{Y_i-\bar Y}
{s_Y+\varepsilon}
}
$$

其中 $\bar Y$ 和 $s_Y$ 分别是组内均值和标准差。

但同一轨迹的所有 Chunk 通常使用相同的：

$$
\hat A_{i,t}=\hat A_i^{\mathrm{GRPO}}
$$

设某个失败 episode 有三个动作块：

相同终局标签无法区分三个动作块

**Chunk 1**

抓取成功

(Y = 0)

**Chunk 2**

搬运成功

(Y = 0)

**Chunk 3**

插入失败

(Y = 0)

教学示意：三段动作共享同一个终局结果，不代表三段动作对最终失败具有相同贡献。

真正希望学习的是：

$$
\boxed{
A^\pi(h_t,A_t)
=
Q^\pi(h_t,A_t)-V^\pi(h_t)
}
$$

也就是执行当前动作相对于该状态下平均动作，究竟改善还是降低了后续成功概率。

这便需要从 Terminal Outcome 进一步估计局部价值变化。

---

## 三、核心数学：为什么相邻状态的价值差可以提供局部信用？

定义历史条件成功价值：

$$
\boxed{
V_t^\pi(H_t)
=
P_\pi(Y=1\mid H_t)
}
$$

这里 $H_t$ 是完整的历史信息，包括已执行的动作、视觉反馈和任务条件。

对一个动作块，定义 Oracle Credit：

$$
\boxed{
\Delta_t^{\mathrm{ora}}
=
V_{t+1}^\pi(H_{t+1})
-
V_t^\pi(H_t)
}
$$

它表示动作执行前后，最终成功概率变化了多少。

### 3.1 推导它与 Advantage 的关系

对已经选定的动作 $A_t$ 条件化：

$$
\begin{aligned}
&\mathbb E[
\Delta_t^{\mathrm{ora}}
\mid H_t,A_t
]\\
=&\
\mathbb E[
V_{t+1}^\pi(H_{t+1})
\mid H_t,A_t
]
-
V_t^\pi(H_t)
\end{aligned}
$$

根据条件期望的塔式法则：

$$
\mathbb E[
V_{t+1}^\pi(H_{t+1})
\mid H_t,A_t
]
=
\mathbb E[Y\mid H_t,A_t]
$$

而：

$$
\mathbb E[Y\mid H_t,A_t]
=
Q_t^\pi(H_t,A_t)
$$

所以：

$$
\boxed{
\mathbb E[
\Delta_t^{\mathrm{ora}}
\mid H_t,A_t
]
=
A_t^\pi(H_t,A_t)
}
$$

这说明如果我们能够知道真实的前后成功概率，那么它们的差值在条件期望下正是策略优势。

### 3.2 为什么整个轨迹的价值变化可以望远镜式相消？

将所有动作块的价值差相加：

$$
\sum_{t=0}^{T-1}
[V_{t+1}^\pi(H_{t+1})-V_t^\pi(H_t)]
$$

中间项依次抵消：

$$
\boxed{
\sum_{t=0}^{T-1}\Delta_t^{\mathrm{ora}}
=
Y-V_0^\pi(H_0)
}
$$

这里最后一个状态的价值等于已实现的终局结果 $Y$。

于是，原本集中在任务结束时的收益变化，被分解成了每一个动作块造成的成功概率变化。

例如：

| 动作阶段 | 成功概率估计 | 本阶段变化 |
|--------|--------|--------|
| 初始 | 0.30 | — |
| 抓取后 | 0.70 | \+0.40 |
| 搬运后 | 0.85 | \+0.15 |
| 插入失败后 | 0 | −0.85 |

总变化：

$$
0.40+0.15-0.85=-0.30
$$

刚好等于：

$$
Y-V_0=0-0.30=-0.30
$$

但这仍只是基于历史条件成功概率的价值分解，不能仅凭该数值断言某个动作是哲学意义或结构因果意义上的唯一失败原因。

## 四、势函数奖励：Ng、Harada、Russell 的经典贡献

1999 年的势函数奖励研究进一步揭示：可以通过特定形式修改学习奖励，而不改变原始任务的最优策略。

设任意状态势函数：

$$
\Phi(s)
$$

定义额外奖励：

$$
\boxed{
F(s,a,s')
=
\gamma\Phi(s')-\Phi(s)
}
$$

新的奖励：

$$
r'=r+F
$$

折扣累计回报为：

$$
G'=
\sum_{t=0}^{T-1}
\gamma^t
\left[
r_t+\gamma\Phi(s_{t+1})-\Phi(s_t)
\right]
$$

展开后可得：

$$
\boxed{
G'
=
G-\Phi(s_0)+\gamma^T\Phi(s_T)
}
$$

如果终止状态势函数为零，或采用满足相应边界条件的无限时域设定，那么额外项不依赖于所选择的动作序列，因而最优策略保持不变。

这是一种非常重要的奖励设计原则。

但不能直接把它和 PRICE 画等号。

PRICE 使用**估计出来、经过置信度门控的势函数差值去修正 GRPO 优势权重**，而不是严格地把固定势函数形式的奖励加到每个环境转移上。

因此，经典 Policy Invariance 定理不自动保证 PRICE 的估计更新与原始目标完全等价。PRICE 的理论对 Oracle Credit 成立，对实际匹配和统计估计则还需要额外分析。

---

## 五、最新论文案例一：PRICE 如何不用 Critic 就估计局部信用？

Yangang Zou、Jiajun Lu、Weitao Zhou、Haibao Yu 等 · 2026-09-30

**[PRICE the Action Chunks: Physical Relational Credit Assignment for Embodied Reinforcement Learning](<https://arxiv.org/abs/2609.38890>)**

作者来自复旦大学、上海创智相关研究机构、北京航空航天大学、清华大学、香港大学、Simple AI 和拓境智能的合作网络。

官方仓库确认 Yangang Zou 与 Jiajun Lu 为共同第一作者，Weitao Zhou 为项目负责人之一，Weitao Zhou、Haibao Yu、Li Zhang 为通讯作者。这里能够确认的是论文合作关系与机构归属，不能仅据此推断他们之间的导师—学生关系。

### 5.1 核心想法：不同轨迹能够为彼此提供证据

假设机器人尝试抓取同一个杯子，执行不同路径后都抵达相似的物理状态。

如果这些状态对应的后续成功率较高，就说明抵达这些状态可能有利于完成任务。

因此不一定需要训练一个额外神经网络：

$$
V_\phi(s)
$$

也可以先寻找**物理上对应的状态**，再统计它们所在轨迹的最终结果。

### 5.2 Step 1：构造物理状态描述子

论文从视觉观测与机器人本体状态构造：

$$
\boxed{
z_{i,t}=
\begin{bmatrix}
\sqrt{w_v}\mathcal N(\phi_v(o_{i,t}))\\
\sqrt{w_p}\mathcal N(\phi_p(p_{i,t}))
\end{bmatrix}
}
$$

其中：

- $\phi_v$：冻结的视觉编码器。
- $\phi_p$：本体状态编码或固定归一化。
- $\mathcal N$：L2 归一化。
- $w_v+w_p=1$：视觉与本体权重。

根据与已有节点原型的余弦相似度：

$$
\operatorname{sim}(z,c_v)\geq\eta
$$

判断是否属于同一物理关系节点。

为什么必须加入本体状态？

因为两张图像看起来相近时，夹爪可能分别处于“已经夹住物体”和“还没有夹住物体”的不同状态。这两种状态对后续成功率的意义截然不同。

不过即使加入本体状态，也不能保证捕获所有隐含接触状态，尤其是摩擦、法向力和物体细微位姿。

### 5.3 Step 2：利用轨迹结果估计节点成功势

设节点 $v$ 有 $n_v$ 条符合条件的轨迹经过，其中 $r_v$ 条最终成功。

最简单的成功概率估计为：

$$
\boxed{
\hat V(v)=\frac{r_v}{n_v}
}
$$

PRICE 还使用不同更新轮次的历史轨迹作为支持数据，并通过策略 KL 变化限制历史证据的有效范围。

实际计算会排除待估计轨迹自身，避免将它的终局标签直接重复用于估计自身节点势函数。

于是一个动作块：

$$
v_t\xrightarrow{A_t}v_{t+1}
$$

对应的局部候选信用为：

$$
\boxed{
\hat\Delta_t
=
\hat V(v_{t+1})-\hat V(v_t)
}
$$

正值表示后继节点的经验成功概率较高，负值则相反。

### 5.4 Step 3：为什么需要统计置信度门控？

假设两个节点只有 3 条支持轨迹：

$$
\hat V(v_t)=\frac13
$$

$$
\hat V(v_{t+1})=\frac23
$$

虽然差值约为 0.333，但证据极少，很可能由样本噪声造成。

PRICE 使用 Hoeffding 风格的置信半径：

$$
\boxed{
\epsilon_v
=
\sqrt{
\frac{\ln(4/\delta)}{2n_v}
}
}
$$

给出节点置信区间：

$$
[L_v,U_v]
=
[
\max(0,\hat V_v-\epsilon_v),
\min(1,\hat V_v+\epsilon_v)
]
$$

再构造价值变化区间：

$$
\boxed{
\mathcal I_t=
[L_{t+1}-U_t,\;
U_{t+1}-L_t]
}
$$

只有当该区间不包含 0，才保留局部信用。否则：

$$
C_t=0
$$

最后一个动作块保持原始 GRPO 优势，而不使用这一局部增量。

### 5.5 一个具体数值例子

假设：

$$
\hat V(v_t)=0.45,\qquad
\hat V(v_{t+1})=0.65
$$

两个节点各有 1,000 条独立支持样本，取：

$$
\delta=0.15
$$

则：

$$
\epsilon\approx0.0405
$$

两节点置信区间分别约为：

$$
[0.4095,0.4905]
$$

$$
[0.6095,0.6905]
$$

于是：

$$
\mathcal I_t\approx[0.119,0.281]
$$

完全大于零，因此局部信用被保留：

$$
\boxed{C_t=+0.20}
$$

但如果每个节点只有 25 条支持样本，置信半径约为 0.256，前后区间明显重叠，局部信用会被门控舍弃。

样本量如何影响局部信用判定？

每节点 25 条样本

# ±0.256

区间重叠，无法确认差值方向

每节点 1000 条样本

# ±0.041

区间分离，接受正信用

教学计算，使用论文的 Hoeffding 风格阈值；这些半径的概率解释依赖样本独立性等条件，不能直接推广到任意自适应重用的数据档案。

### 5.6 Step 4：把局部信用加入动作优化

PRICE 最终使用：

$$
\boxed{
\hat A_{i,t}^{\mathrm{PRICE}}
=
\hat A_i^{\mathrm{GRPO}}
+\lambda C_{i,t}
}
$$

其中 $\lambda$ 控制局部信用的重要程度。

这样，一次失败轨迹中的有效抓取动作，可能因为 $C_t>0$ 而得到比原始轨迹优势更积极的学习权重。

注意，当：

$$
\hat A_i^{\mathrm{GRPO}}<0
$$

但 $\lambda C_{i,t}>0$ 时，最终优势未必变成正数；它也可能只是从较强负值变成较弱负值。

**因此 PRICE 并不是简单地把失败轨迹中的部分动作改成成功标签，而是在原有轨迹级学习信号上叠加有统计证据的局部修正。**

## 六、PRICE 实验：哪些数字真正有说服力？

### 6.1 LIBERO 与 RoboTwin 2.0

PRICE 在 LIBERO 四套件的结果



| suite | OpenVLA-OFT-One | PRICE |
| --- | --- | --- |
| Spatial | 63.6% | 99.2% |
| Object | 54.9% | 99.6% |
| Goal | 59.6% | 99.4% |
| Long | 17.3% | 97.6% |



根据 PRICE Table 1 重绘，比较该论文的 one-trajectory-per-task 初始化与 PRICE 完整后训练结果，并非纯粹的信用分配模块消融。

在 LIBERO 上，PRICE 的四套件平均成功率达到 99.0%；作为参考，SRPO 报告为 99.2%，RLinf-VLA 报告为 98.0%。不过各方法的视觉输入配置、训练机制和数据预算不完全相同，横向排名不能直接作为严格的单变量算法优劣结论。

在 RoboTwin 2.0 的六个选定任务上，PRICE 平均达到 90.0%，而其 SFT 初始化为 31.9%。这里的 58.1 个百分点包含整个 RL 后训练收益，不能全部归因于局部信用分配。

### 6.2 更关键的是同预算消融

| 方法 | 平均成功率 |
|--------|--------|
| GRPO | 93.9% |
| PRICE 去掉历史证据 | 94.0% |
| PRICE 去掉置信门控 | 96.9% |
| 完整 PRICE | **98.3%** |

这些结果来自 LIBERO-Spatial 与 Object，使用相同初始化、交互预算和优化设置，均训练 63 步。

完整方法比 GRPO 提高 4.4 个百分点，而去掉历史证据后几乎退化到 GRPO 水平。这比跨论文排名更直接地说明**跨轨迹历史支持与置信门控共同发挥了作用**。

### 6.3 真机实验

论文使用 $\pi_{0.5}$ 作为基础策略，在两个 HiFi-UMI 任务上进行离线适应。

真实机器人 · 完全相同离线数据与优化预算

| 任务 | GRPO-AWR | PRICE-AWR |
|--------|--------|--------|
| Remote Insertion | 42.5% | **55.0%** |
| Produce Sorting | 52.5% | **67.5%** |
| 宏平均 | 47.5% | **61.25%** |

论文 Figure 4 与真机实验章节。共同使用 400 条示教训练后的 checkpoint，每任务收集 60 条 rollout，优化阶段不追加在线采集。

由于真实机器人 AWR 对照共享数据、随机种子和优化预算，实验对信用分配的独立价值提供了更直接的证据。

但依然不能忽略物理状态匹配的误差。如果某个节点把“稳定抓取”和“即将滑落”合并到一起，后续成功率就会混合不同物理状态，错误信用可能直接影响策略更新。

---

## 七、最新论文案例二：Rollback 如何从世界模型中获得反事实信用？

2026 年 10 月 26 日首发 · 智元机器人、北航、NUS 等联合研究

**[Rollback: Experience Backtracking in World Models for Policy Improvement](<https://arxiv.org/abs/2610.36068>)**

作者包括 Jiayi Luo、Yang Zhang、Liliang Chen、Nan Wang、Si Liu、Shuicheng Yan 等。

这一研究由智元机器人的世界模型研究体系提供项目展示，与 GE-Sim 2.0 等工作形成连续的工程路线。能够确认的是项目合作、共同作者及所公开的模型体系；不应据此假定这些作者之间存在特定导师关系。

### 7.1 作者原始 Figure：世界模型如何回溯？

## Rollback · 作者原始方法架构图

App source (HTML and JavaScript)

![Rollback official framework diagram showing experience-backtracking search, shared-context tree-structured action values, and LoRA-based world-model policy co-evolution](<https://rollback-wm.github.io/assets/fig/framework.jpg>)

原图来源：Rollback 作者官方项目页，Method 部分。[查看作者官网原始方法图与实验视频](<https://rollback-wm.github.io/>)。图中展示回溯搜索、同一决策点的树结构比较，以及世界模型与机器人策略共同更新。

### 7.2 为什么世界模型具有真机没有的能力？

在真实机器人上，如果第一次抓取失败，要比较另一种抓法，通常需要重新复位环境并再次执行。

但在世界模型中，可以保存某个历史状态：

$$
z_t
$$

然后从相同状态生成不同动作分支：

$$
A_t^{(1)},A_t^{(2)},\ldots,A_t^{(K)}
$$

预测各自的最终任务结果：

$$
Y^{(1)},Y^{(2)},\ldots,Y^{(K)}
$$

从而估计不同动作的相对价值。

例如从同一状态出发：

$$
\hat Q(z_t,A^{(1)})=0.75
$$

$$
\hat Q(z_t,A^{(2)})=0.50
$$

$$
\hat Q(z_t,A^{(3)})=0.00
$$

它们可以被用作高、中、低质量动作的比较监督。

这里的数值用于说明作者 Figure 中的树结构比较，并不构成精确的真实世界动作成功概率。

### 7.3 反事实优势的基本形式

给定同一状态的候选动作集，可以使用分支回报形成局部比较：

$$
\boxed{
\hat A_{\mathrm{tree}}(z,a)
=
\hat Q_{\mathrm{tree}}(z,a)
-
b_{\mathrm{tree}}(z)
}
$$

其中 $b_{\mathrm{tree}}(z)$ 可以是同一节点各动作的平均预测回报或其他基线。

这样就避免了简单地给整条轨迹相同终局权重。

Rollback 实际通过 Experience-backtracking MCTS、树结构质量估计和优势条件策略更新构成完整流程，以上公式只是其思想的简化数学表达，并非论文中全部搜索和蒸馏细节。

### 7.4 世界模型误差怎么办？

这是 Rollback 最重要的工程部分之一。

如果世界模型预测错误，它可能在幻想轨迹中认为某个动作能成功，而真机实际上会失败。

因此作者并非只利用一个固定的视频世界模型，而是构造：

$$
\text{真实机器人执行}
\rightarrow
\text{真实数据回放}
\rightarrow
\text{世界模型更新}
\rightarrow
\text{新一轮反事实搜索}
$$

使用轻量 LoRA 适应修正世界模型动力学，再继续训练策略。

作者将这种机制称为 Test-time Physics Grounding（测试时物理反馈校准）。它与上一讲的在线动力学适应具有明显的技术联系。

### 7.5 真机成绩

Rollback · 三项真实机器人任务成功率



| task | SFT | RISE + 同一世界模型 | Rollback |
| --- | --- | --- | --- |
| 积木抽取 | 48.67% | 58.67% | 69.33% |
| 投球入桶 | 23.33% | 28.89% | 40% |
| 桌面冰壶 | 48.89% | 52.59% | 64.44% |



根据作者 [官方项目页](<https://rollback-wm.github.io/>) 的三项真实机器人评测重绘。所有方法从同一 $\pi_{0.5}$ 初始化，RISE 使用相同 GE-Sim 2.0 世界模型实现。

Rollback 相比上述最强对照的绝对成功率增益分别为：

积木抽取

# \+10.67 pp

投球入桶

# \+11.11 pp

桌面冰壶

# \+11.85 pp

官方项目还报告，在冰壶任务的世界模型验证中，开放循环 RGB L1 误差从 19.52 降至 12.96，表明随着真实数据更新，模型的预测质量有所改善。

但要注意，Rollback 的额外搜索、世界模型更新和分布式计算都具有成本。因此其成功率收益不能视为零额外计算条件下的收益。

---

## 八、PRICE 与 Rollback 的本质差异

| 维度 | PRICE | Rollback |
|--------|--------|--------|
| 局部信用来源 | 历史真实 rollout 的物理关系 | 世界模型中同状态的动作分支 |
| 是否需要训练世界模型 | 不需要额外 Critic/WM | 需要可执行的世界模型 |
| 信用估计 | 前后节点经验成功概率差 | 同决策点不同动作结果对比 |
| 核心优势 | 利用真实经验、避免额外评估器 | 可主动探索现实中未执行的动作 |
| 主要风险 | 错误状态匹配、历史策略偏移 | 世界模型偏差、模拟结果失真 |
| 计算开销 | 图匹配与统计估计 | 搜索、视频预测、模型适应 |

二者的关系很有启发性。

PRICE 更接近利用实际经验建立一个非参数价值估计；Rollback 更接近利用可回溯世界模型进行近似反事实实验。

但**观察到两条轨迹进入相似状态，不等于严格证明两个状态具有相同的因果未来**；世界模型从同一节点生成两个分支，也不意味着这些分支就是正确的物理反事实。

二者都需要通过独立的状态匹配与真实后果验证降低归因误差。

---

## 九、科研启示：PGWM、QGF 与长时序 Memory 能怎样利用局部信用？

对于现有 Action Chunking 策略，可以考虑三种互补信息：

$$
E_t^{\mathrm{WM}}
=
\|\hat z_{t+1}-z_{t+1}\|
$$

世界模型预测误差用于判断预测与现实是否一致。

$$
\Delta_t^{\mathrm{credit}}
=
\hat V(H_{t+1})-\hat V(H_t)
$$

局部信用用于判断该动作块是否改善任务完成概率。

$$
Q(s,A)
$$

动作价值函数用于比较不同候选动作的预期收益。

这三个量不应混为一谈。

一个动作块可以具有很低的预测误差，却让任务成功概率下降。例如世界模型准确预测了机器人会碰倒支撑块。

反过来，一个动作块可能具有较大的预测误差，但最终修正了一个有利的抓取姿态，提升任务成功概率。

### 9.1 值得研究的组合方向

可以将现有动作块验证与局部信用估计结合：

$$
\boxed{
\text{预测一致性}
+
\text{局部成功势变化}
+
\text{候选动作价值}
}
$$

其中预测一致性决定何时怀疑模型与现实失配，局部信用判断某段动作是否实际有利于最终任务，QGF 则尝试调整候选动作，使它们具有更高价值。

不过，需要分别验证这三项信息是否提供独立增益，避免把多个高度相关的分数堆叠后，误认为产生了新的理论贡献。

### 9.2 Memory 的作用

跨轨迹信用分配对历史数据依赖很大。

可以把每个动作块边界存入一种结构化经验记忆：

$$
M_t=
\{
z_t,A_t,z_{t+1},Y,
\mathrm{task},\mathrm{policy\ version}
\}
$$

这种 Memory 不仅回答“过去做过什么”，还能回答：

**过去是否到达过相似物理状态？那个状态之后通常能否完成任务？**

但需要根据策略版本、任务条件和时间差限制可复用的历史样本，否则旧数据可能造成价值估计偏差。

---

## 十、科研实验设计：如何真正证明局部信用分配有效？

建议固定同一个 $\pi_{0.5}$ 或 WAM checkpoint，在 LIBERO-Long 或 RoboTwin 长时序任务上设计消融。

| 实验组 | 信用分配方法 | 要隔离的因素 |
|--------|--------|--------|
| A | 终局 GRPO | 轨迹级基础学习 |
| B | GAE / Learned Critic | 参数化价值估计 |
| C | 势函数 Reward Shaping | 手工或学习势函数 |
| D | PRICE 风格关系图 | 跨轨迹真实经验 |
| E | World Model Counterfactual | 同状态多动作比较 |
| F | D + E | 真实证据与模拟分支是否互补 |

为了公平，建议固定总真实交互数、训练优化步数、基础策略初始化、任务随机种子、动作块长度和评测协议，同时单独报告额外世界模型训练、推理及搜索消耗的 GPU 小时。

尤其值得设计三组诊断实验。

**第一组：真实局部价值验证。** 在仿真器中保存动作块前后的完整状态，分别从这些状态独立继续执行多次，估计真实的继续成功概率，再与信用预测比较。

**第二组：物理匹配错误压力测试。** 人为改变夹爪接触状态、物体旋转角和视觉背景，观察相似度匹配是否把不等价物理状态错误合并。

**第三组：错误世界模型反事实。** 系统性扰动摩擦、接触参数与视频预测误差，测试模拟分支对动作排序的影响，并检查模型更新是否能恢复正确的局部信用方向。

最终应同时报告任务成功率、信用符号准确率、局部信用与真实继续成功率差异的 Rank Correlation、错误信用采纳率、额外计算时间和端到端训练样本效率。

如果组合方法的成功率提高了，却不能证明局部信用方向与独立的物理后果一致，那么不能轻易将收益归因于更准确的信用分配。

## 十一、理论边界与常见误区

**误区一：失败轨迹中的全部动作都应该获得负优势。** 轨迹级策略梯度可以在统计意义上有效，但无法区分单个动作块的相对贡献。细粒度信用就是为改善这种学习信号而引入。

**误区二：势函数发生正变化意味着该动作导致成功。** 势函数变化反映条件成功概率或任务进展的估计，不等于严格的结构因果证明。

**误区三：使用 Hoeffding 置信区间就保证信用完全正确。** 对自适应挑选、重复利用和来自不同策略的数据，必须谨慎处理统计依赖和分布偏移。

**误区四：世界模型能够生成反事实，就表示反事实正确。** 只有在世界模型对该状态与动作分布具有足够保真度时，模拟分支才有可靠的决策价值。

**误区五：PRICE 取得 99% 成功率说明已经解决了全部长时序信用分配问题。** 该结果依赖 LIBERO 的特定任务分布和评测协议，真实机器人中复杂接触、跨任务泛化及 OOD 状态匹配依然存在开放问题。

---

## 十二、课后思考题

**数学推导题**

假设某任务依次经过四个价值节点：

$$
V_0=0.2,\quad
V_1=0.6,\quad
V_2=0.75,\quad
V_3=0
$$

请计算每个动作块的局部价值变化，并证明它们的总和等于 $Y-V_0$。

进一步解释，为什么即使第三个动作块的局部信用为负，也不能仅凭该数值确定它是本次失败的唯一因果原因。

**科研设计题**

假设你已经拥有一个冻结的 $\pi_{0.5}$ 和一个 JEPA 世界模型。你想比较 PRICE 风格的物理状态关系图与 Rollback 风格的世界模型分支搜索。

请设计一个完全相同真实交互预算下的实验，使两种方法都对同一批动作块输出局部信用。解释如何获得独立的信用参考真值，怎样避免状态抽象带来的共同评价偏差，以及如何在相同额外 GPU 预算下比较两种方法。

## 十三、参考文献与人物谱系资料

1. Barto, Sutton &amp; Anderson. *Neuronlike Adaptive Elements That Can Solve Difficult Learning Control Problems*\. IEEE TSMC, 1983.
2. Sutton. *Learning to Predict by the Methods of Temporal Differences*\. Machine Learning, 1988. [原论文](<https://mlanthology.org/mlj/1988/sutton1988mlj-learning/>)
3. Ng, Harada &amp; Russell. *Policy Invariance Under Reward Transformations*\. ICML, 1999. [经典论文](<https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf>)
4. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*\. 2015. [GAE 论文](<https://arxiv.org/abs/1506.02438>)
5. Arjona-Medina et al. *RUDDER: Return Decomposition for Delayed Rewards*\. NeurIPS, 2019. [RUDDER 论文](<https://mlanthology.org/neurips/2019/arjonamedina2019neurips-rudder/>)
6. Zou et al. *PRICE the Action Chunks*\. 2026-09-30. [论文](<https://arxiv.org/abs/2609.38890>) · [作者仓库](<https://github.com/LogosIntelligenceLab/PRICE>)
7. Luo et al. *Rollback: Experience Backtracking in World Models for Policy Improvement*\. 2026-10-26. [论文](<https://arxiv.org/abs/2610.36068>) · [原始方法图与演示](<https://rollback-wm.github.io/>)
8. [UMass Amherst：Barto–Sutton 师承与研究关系](<https://www.cics.umass.edu/news/barto-2024-acm-turing-award>)。
9. [Berkeley：Andrew Ng 博士论文及导师信息](<https://www2.eecs.berkeley.edu/Pubs/TechRpts/2003/8222.html>)。

---

**一句话总结：** 长时序机器人的强化学习不能只关心最终是否成功，还需要判断每个动作块怎样改变了后续成功的可能性；从 Sutton 的 TD、Ng 的势函数奖励，到 PRICE 的跨轨迹价值估计与 Rollback 的世界模型反事实，核心演进是让稀疏的终局反馈转化为更准确、可验证的局部学习信号。
