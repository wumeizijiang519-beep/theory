# 第027讲｜控制屏障函数（CBF）与 VLA 安全过滤：如何在不重新训练策略的情况下实现全身避障？

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

2026 年 11 月 9 日

难度 ★★★★★  预计 20–25 分钟  前置：FK/Jacobian、最优化、MPC、VLA、机器人动力学

上一讲研究了 Residual RL：冻结原始 VLA，再用小型强化学习策略修正动作，提高末端操作精度。

但是存在一个非常重要的区别：

**强化学习能够提高任务成功率，却不意味着它生成的动作满足碰撞和物理安全约束。**

假设机械臂已经正确抓住一个杯子，正准备绕过桌面障碍物。即使末端执行器的路径没有发生碰撞，机械臂肘部或被抓住的杯子也可能撞上周围物体。

本讲研究一种与 VLA 解耦的安全控制架构：让 VLA 负责完成任务，使用 **Control Barrier Function（CBF，控制屏障函数）** 在控制执行层对动作进行实时安全过滤。

重点分析两篇近期论文：

- [VLPSA: Vision-Language-Poisson-Safe Actions](<https://arxiv.org/abs/2609.22462>)（2026 年 9 月）。
- [WBAG: A Whole-Body and Attached-Geometry Safety Framework](<https://arxiv.org/abs/2610.01083>)（2026 年 10 月）。

二者将 CBF 从传统避障扩展到 VLA 动作块、整条机器人运动链以及抓取物体的联合安全控制。

---

## 一、研究动机：为什么安全不能完全交给 VLA？

设预训练 VLA 生成未来 $H$ 步动作：

$$
A_t=\pi_\theta(o_t,l)
=[a_t,a_{t+1},\ldots,a_{t+H-1}]
$$

其中 $o_t$ 是观测，$l$ 是语言任务。

即使该策略在训练任务上具有很高成功率，也可能出现三个问题。

第一，模型并不知道所有潜在碰撞边界。例如训练时桌面始终没有障碍，部署时有人临时放了一个盒子。

第二，Action Chunking 具有一定的开环执行特性。障碍物可能在两个 VLA 推理周期之间突然进入机械臂工作空间。

第三，即使进行了安全的末端路径规划，机械臂其他连杆和被抓取的物体仍可能撞击环境。

三种不同的碰撞风险

**末端碰撞**

夹爪或手腕与障碍物接触

**全身碰撞**

肘部、前臂或其他连杆碰撞

**附着物碰撞**

已抓取物体撞到周围环境

解决思路不是简单地让 VLA 多输出一个“注意安全”的 token，而是额外构建一个具有明确物理约束的执行层：

$$
\boxed{
\text{VLA 名义动作}
\rightarrow
\text{CBF 安全过滤}
\rightarrow
\text{底层机器人控制}
}
$$

它与上一讲的 Residual RL 正好互补：Residual RL 优化任务性能，CBF Safety Filter 负责约束所定义的安全集合。

## 二、CBF 的基本数学：什么是前向不变安全集？

### 2.1 定义安全集合

考虑控制仿射动力学：

$$
\boxed{
\dot x=f(x)+g(x)u
}
$$

其中 $x\in\mathbb R^n$ 为状态，$u\in\mathbb R^m$ 为控制输入，$f$ 是自然动力学，$g$ 描述控制输入如何改变状态。

定义一个连续可微的安全函数：

$$
h(x)\in\mathbb R
$$

并构造：

$$
\boxed{
\mathcal C=\{x:h(x)\geq0\}
}
$$

它的物理含义是：

| 条件 | 状态 |
|--------|--------|
| $h(x)>0$ | 处于所定义的安全区域内部 |
| $h(x)=0$ | 正好位于安全边界 |
| $h(x)<0$ | 已违反安全约束 |

例如对一个简化的机器人末端和球形障碍物：

$$
h(p)=\|p-p_{\mathrm{obs}}\|^2-r_{\mathrm{safe}}^2
$$

其中 $p$ 为末端位置，$p_{\mathrm{obs}}$ 为障碍物中心，$r_{\mathrm{safe}}$ 包含碰撞半径与额外缓冲。

但机器人真正需要的是保证：如果最初处于安全集合，后续执行能否一直留在集合中？

这一性质称为 Forward Invariance（前向不变性）。

### 2.2 从屏障函数导数推导安全条件

沿系统轨迹对 $h(x)$ 求时间导数：

$$
\dot h(x,u)
=
\nabla h(x)^\top[f(x)+g(x)u]
$$

用 Lie Derivative 表示：

$$
\dot h=L_fh+L_gh\,u
$$

常见的零化控制屏障函数约束为：

$$
\boxed{
L_fh(x)+L_gh(x)u\geq-\kappa h(x)
}
$$

其中 $\kappa>0$ 是屏障参数。

在满足相关光滑性、控制可行性、解存在性等条件时，这个微分不等式可以用于保证安全集的前向不变性。

### 2.3 为什么这个条件能够阻止越界？

由：

$$
\dot h\geq-\kappa h
$$

可得到：

$$
\frac{d}{dt}(e^{\kappa t}h(t))\geq0
$$

因此：

$$
e^{\kappa t}h(t)\geq h(0)
$$

即：

$$
\boxed{
h(t)\geq h(0)e^{-\kappa t}
}
$$

如果：

$$
h(0)\geq0
$$

那么：

$$
h(t)\geq0
$$

这就是 CBF 保持安全的核心数学直觉。

它并不是提前预测所有未来轨迹，而是不断限制当前控制输入，使系统不能以违反屏障条件的方式穿越安全边界。

**特别注意：** 这个结论以约束能够持续满足为前提，并不适用于感知严重失准、控制器饱和、求解器违反约束等任意情况。

## 三、数值例子：机械臂接近障碍物时，CBF 如何修改动作？

考虑一维机器人，位置为 $x$，障碍物边界在 $x_{\mathrm{obs}}$，需要保持至少 $r$ 的安全距离。

假设机器人位于障碍物右侧：

$$
h=x-x_{\mathrm{obs}}-r
$$

机器人可以直接控制速度：

$$
\dot x=u
$$

如果障碍物静止：

$$
\dot h=u
$$

CBF 约束为：

$$
\boxed{u\geq-\kappa h}
$$

设当前安全裕度：

$$
h=0.01\ \mathrm m
$$

名义 VLA 要求向障碍物运动：

$$
u_{\mathrm{nom}}=-0.15\ \mathrm{m/s}
$$

取：

$$
\kappa=5\ \mathrm{s^{-1}}
$$

则安全约束要求：

$$
u\geq-5\times0.01=-0.05\ \mathrm{m/s}
$$

因此最近的可行速度为：

$$
\boxed{u^*=-0.05\ \mathrm{m/s}}
$$

CBF 对当前速度的最小修改

VLA 名义速度

# −0.15 m/s

靠近障碍物过快

CBF 过滤后速度

# −0.05 m/s

满足当前屏障约束

![原讲义教学示意图 1](../assets/027/diagram-1.svg)

如果控制周期为 20 ms，假设速度被精确跟踪，原始动作会靠近 3 mm，而过滤后的动作只靠近 1 mm。

当 $h\rightarrow0$ 时：

$$
u\geq0
$$

机器人不能继续向障碍物内部运动。

### 动态障碍物怎么办？

现在让障碍物自身移动：

$$
h(x,t)=x-x_{\mathrm{obs}}(t)-r
$$

则：

$$
\dot h=u-\dot x_{\mathrm{obs}}
$$

所以：

$$
\boxed{
u\geq\dot x_{\mathrm{obs}}-\kappa h
}
$$

如果障碍物向机器人靠近，速度为 $0.03\ \mathrm{m/s}$，仍有 $h=0.01\ \mathrm m$，则：

$$
u\geq0.03-0.05=-0.02\ \mathrm{m/s}
$$

机器人就必须进一步减慢接近速度。

这说明动态环境的 CBF 不只需要当前障碍物位置，还需要考虑障碍物运动与感知更新延迟。

## 四、CBF-QP：如何尽量保留 VLA 原来的任务意图？

CBF 只规定哪些动作满足安全条件，但通常不直接决定机器人应该完成什么任务。

因此最常见的架构是让 VLA 提供名义动作：

$$
u_{\mathrm{nom}}=\pi_{\mathrm{VLA}}(o,l)
$$

然后通过二次规划（Quadratic Programming，QP）寻找一个尽可能接近原始动作的安全输入：

$$
\boxed{
\begin{aligned}
u^*=\arg\min_u\quad&
\frac12(u-u_{\mathrm{nom}})^\top
W(u-u_{\mathrm{nom}})\\
\mathrm{s.t.}\quad&
L_fh_i+L_gh_i\,u+\kappa_i h_i\geq0\\
&u_{\min}\leq u\leq u_{\max}
\end{aligned}
}
$$

其中 $W\succ0$ 是动作偏差的权重矩阵。

这个优化问题表达了清晰的优先级：

**首先满足所定义的安全约束，然后在安全动作中选择最接近 VLA 期望的动作。**

如果任务跟踪要求也写成 Control Lyapunov Function（CLF）约束，可以为 CLF 添加松弛变量，以便必要时牺牲任务跟踪来保持安全。

但原则上不应随意放松 CBF 的安全约束。若安全约束本身因控制限幅或几何冲突而不可行，就需要明确触发后备控制或异常停止，而不是悄悄返回一个未经验证的动作。

## 五、如何把 CBF 扩展到整个机械臂？

此前的示例只有一个末端点，而真实机械臂包含多个连杆。

### 5.1 从工作空间映射到关节空间

设机器人关节角：

$$
q\in\mathbb R^n
$$

第 $i$ 个连杆上的接触候选点：

$$
y_i=\varphi_i(q)
$$

其中 $\varphi_i$ 是由 FK 确定的点位置函数。

若底层控制量是关节速度：

$$
\dot q=v
$$

则：

$$
\dot y_i=J_i(q)v
$$

其中：

$$
J_i(q)=\frac{\partial\varphi_i}{\partial q}
$$

是该点的线速度 Jacobian。

定义工作空间安全函数 $h_{\mathrm{ws}}(y,t)$，则第 $i$ 个连杆点的安全函数为：

$$
h_i(q,t)=h_{\mathrm{ws}}(\varphi_i(q),t)
$$

通过链式法则：

$$
\boxed{
\dot h_i=
\nabla_yh_{\mathrm{ws}}(y_i,t)^\top
J_i(q)v
+
\frac{\partial h_{\mathrm{ws}}}{\partial t}
}
$$

因此，对每个采样点建立 CBF 约束后，可以得到一组关于关节速度 $v$ 的线性不等式。

只要优化问题构造正确，就可以使用 QP 在每个控制周期快速计算。

### 5.2 为什么有限采样点可能遗漏碰撞？

真实机械臂表面是连续几何体。如果只在肘关节、手腕、夹爪等少数位置放置采样点，两个采样点之间的连杆仍可能碰撞。

因此，仅仅检查：

$$
h_i(q)\geq0,\quad i=1,\ldots,N
$$

一般不能保证整个连续表面安全。

一种处理方法是建立具有明确覆盖半径的表面采样，并对障碍物占据空间进行保守膨胀，使未采样区域也被安全边界覆盖。

这里存在明确的工程权衡：

| 采样方式 | 优点 | 潜在问题 |
|--------|--------|--------|
| 少量关键点 | 计算快 | 容易漏检连杆中段 |
| 高密度表面采样 | 更好覆盖几何形状 | 约束数量增加 |
| 保守几何包络 | 可控制漏检风险 | 可能限制正常操作空间 |

此外，抓取物体后，安全几何还会发生变化。

### 5.3 被抓取物体为什么必须纳入安全集合？

假设机械臂夹爪保持安全，但抓住的杯子向外伸出 12 cm。只对夹爪加 CBF，完全可能让杯子撞到障碍物。

若物体相对于末端执行器的位姿在抓取期间保持不变：

$$
T_{wo}=T_{we}(q)T_{eo}
$$

其中 $T_{we}$ 为世界到末端变换，$T_{eo}$ 为末端到物体变换。

物体表面的采样点就可以通过该变换映射到世界坐标，加入安全过滤器。

但这个处理依赖抓取刚性与物体几何估计。若物体在夹爪内发生明显滑动，原有附着模型就需要更新，不能继续假设其表面采样位置准确。

---

## 六、最新论文案例一：VLPSA

2026 年 9 月 18 日 · arXiv 预印本 · California Institute of Technology

**[VLPSA: Vision-Language-Poisson-Safe Actions for Full-Body Safety of Learned Policies](<https://arxiv.org/html/2609.22462>)**

作者 Meg Wilkinson、Emily Fourney、Joel W. Burdick、Aaron D. Ames。

该研究将基于泊松方程构建的安全函数（Poisson Safety Functions，PSF）引入 VLA 机器人操作，在不修改预训练策略参数的情况下保护整条机械臂和抓取物体。

### 6.1 作者原始 Figure 1：完整架构

## VLPSA · 原始方法架构图

App source (HTML and JavaScript)

![VLPSA original Figure 1: VLA, RGB-D sensors, occupancy maps, multi-resolution Poisson Safety Functions, CBF filtering and grasped object samples](<https://arxiv.org/html/2609.22462v1/rarchupdate_comp_fin.png>)

原图来源：Wilkinson et al., arXiv:2609.22462v1, Figure 1。[查看作者原始高清图](<https://arxiv.org/html/2609.22462v1/rarchupdate_comp_fin.png>)。

系统并不是用一个神经网络替代机器人安全控制，而是分成三个时间尺度运行。

VLPSA 真机部署的三层控制频率

VLA 策略查询

# 10 Hz

生成动作块

PSF/占据图更新

# 40 Hz

更新环境安全表示

安全过滤器

# 150 Hz

修正当前控制输入

作者在 Franka FR3 实验中的配置。安全过滤器使用最近一次 PSF 更新，因此 150 Hz 不代表环境几何也以 150 Hz 更新。

### 6.2 为什么使用泊松方程构造安全函数？

传统 CBF 经常需要人工构造一个关于障碍物距离的解析函数。但对于复杂、凹形、动态变化的三维场景，手写安全函数并不方便。

VLPSA 从感知生成的占据空间中构建自由空间 $\Omega$，然后解一个椭圆型偏微分方程：

$$
\boxed{
\begin{cases}
\Delta h_0(y)=f(y),&y\in\Omega\\
h_0(y)=0,&y\in\partial\Omega
\end{cases}
}
$$

其中 $\Delta$ 是 Laplace 算子，$\partial\Omega$ 是环境障碍物边界，论文选择负的源项 $f(y)$。

在合适的区域与边界条件下，可以利用椭圆型 PDE 的最大值原理，使 $h_0$ 在自由空间内部为正，在障碍物边界为零。

这样就能从环境几何自动构造一类平滑安全函数。

进一步利用：

$$
h_i(q,t)=h_0(\varphi_i(q),t)
$$

即可得到全身机械臂的 CBF 约束。

**但不能认为任何泊松方程解天然都是有效 CBF。** 仍需要验证其正则性、边界梯度、控制可行性等数学条件。

### 6.3 为什么引入多分辨率 PSF？

如果整个工作空间都使用很密集的三维网格，泊松方程求解代价会迅速增加。

VLPSA 因此使用两个分辨率：

**粗网格（Coarse Grid）**

3 cm 分辨率，覆盖整个机器人工作空间，保证大范围运动可以快速获得安全约束。

**细网格（Fine Grid）**

1 cm 分辨率，主要覆盖操作区域，使接近复杂障碍物时能够获得更精细的几何表示。

作者将粗、细两个安全函数组合为：

$$
\boxed{
h(y)=\max\{h_c(y),h_f(y)\}
}
$$

但是 $\max$ 在两函数交叉处不一定可微，不能简单直接代入普通光滑 CBF 公式。

论文通过对两个函数分别施加经过修正的屏障约束，避免显式求解不可微最大值的梯度。

## VLPSA · 原始 Figure 2 多分辨率安全场

App source (HTML and JavaScript)

![VLPSA original Figure 2 showing fine-grid usage and coarse versus fine Poisson Safety Function regions](<https://arxiv.org/html/2609.22462v1/multigrid.png>)

原图来源：Wilkinson et al., Figure 2。[查看原始图像](<https://arxiv.org/html/2609.22462v1/multigrid.png>)。

在论文报告的 RTX 4090 配置下，多分辨率方法完整一次更新平均耗时约 8.5 ms，而同等任务空间上的均匀 1 cm 网格约需 261.6 ms。

但 8.5 ms 包含泊松求解和其他处理，不应将其误称为单次 QP 耗时；QP 部分平均约为 1.35 ms。

## 七、VLPSA 实验结果：安全率提高是否牺牲了成功率？

论文在 SafeLIBERO 中评估 $\pi_{0.5}$ 策略。实验涵盖 Spatial、Object、Goal 和 Long 四个套件，共 16 个任务、32 类场景，每类场景评估 50 个 episode。

这里需要区分三个不同指标：

$$
SR=P(\text{任务成功})
$$

$$
CAR=P(\text{无评测定义的碰撞})
$$

$$
SSR=P(\text{任务成功}\cap\text{无碰撞})
$$

其中 SSR（Safe Success Rate）不是 $P(\text{无碰撞}\mid\text{成功})$，而是同时满足任务成功与安全条件的比例。

SafeLIBERO 全部任务平均结果



| method | 碰撞规避率 CAR | 安全成功率 SSR |
| --- | --- | --- |
| 原始 π0.5 | 23.1% | 18.3% |
| VLSA* | 73% | 54.4% |
| VLPSA | 91.2% | 52.1% |



| 方法 | 任务成功 SR | 无碰撞 CAR | 安全成功 SSR |
|--------|--------|--------|--------|
| 原始 $\pi_{0.5}$ | 49.1% | 23.1% | 18.3% |
| VLSA\* | 68.1% | 73.0% | 54.4% |
| VLPSA | 55.5% | 91.2% | 52.1% |

根据论文 Table II 重绘；全部方法在作者统一修改后的协议下评测。

可以得出三个不同层面的结论。

第一，VLPSA 将无碰撞率从 23.1% 提高到 91.2%，在作者的统一评测协议下具有明显优势。

第二，VLPSA 的总体任务成功率为 55.5%，低于 VLSA\* 的 68.1%。这说明更保守的全身保护会改变某些任务的可达路径和执行过程。

第三，VLPSA 的安全成功率 52.1%，略低于 VLSA\* 的 54.4%。论文指出，二者的差异未显示出明确统计优势，因此**不能笼统声称 VLPSA 在所有指标上均优于 VLSA**\*。

### 为什么安全过滤反而可能导致任务失败？

设 VLA 希望沿直线通过两个障碍物之间的狭窄间隙，但该间隙不足以容纳机械臂与已抓取物体。

CBF 会不断修改名义动作，阻止机器人进入该区域。

问题在于，VLA 仍可能坚持原计划，不断输出朝向受阻方向的动作。

于是系统出现：

$$
\text{VLA 继续前进}
\quad\leftrightarrow\quad
\text{CBF 持续阻止}
$$

机器人虽然没有发生碰撞，却可能原地停滞。

这说明 **CBF 擅长安全过滤，不负责重新规划任务的全局可行路径**。

如果安全过滤持续产生显著动作修正，可能还需要向高层 VLA 或世界模型反馈“当前名义路径不可执行”，触发路径或任务级重规划。

## 八、最新论文案例二：WBAG（2026 年 10 月）

2026 年 10 月 1 日首次提交 · 10 月 7 日更新 · arXiv 预印本

**[WBAG: A Whole-Body and Attached-Geometry Safety Framework for Vision-Language-Action Manipulation](<https://arxiv.org/abs/2610.01083>)**

作者 Samuel Zhen、Siwon Jo、Yanze Zhang、Wenhao Luo。

WBAG 与 VLPSA 研究同一个关键方向，但具体实现不同。

VLPSA 从环境占据图求解 Poisson Safety Function，通过全身采样构造 CBF；WBAG 更强调显式建立完整机器人和抓取物体的几何模型，并使用可微的几何安全表示，在 VLA 原生六维操作空间命令上进行最小干预。

WBAG · SafeLIBERO 报告结果

Scene Safety

# 97.38%

场景层面的安全率

Safe Success

# 59.38%

安全且成功的比例

来自 WBAG 作者论文摘要。

WBAG 值得研究的不是又增加了一个安全网络，而是它明确提出：**抓取前后的受保护几何集合不同，CBF 安全模型也必须随任务状态更新。**

但是不能直接把它的 97.38% 与 VLPSA 的 91.2% 当作同一协议下的胜负比较。两篇论文使用不同的碰撞评估定义、方法设置与实验流程。

此外，WBAG 的严格前向不变性论证依赖固定抓取模式、精确接触几何查询和严格满足安全约束等条件。实际部署中的有限候选点搜索与约束松弛不自动继承完全相同的保证。

## 九、真机部署：VLPSA 是否已经具有完整安全保证？

作者在 Franka FR3 上使用 $\pi_{0.5}$ 进行验证。VLA 使用 430 条遥操作示教微调，训练示教不包含障碍物。

实验展示了在桌面拥挤环境中抓取香蕉并放入碗，以及在动态障碍物和人为干扰下维持避障的执行过程。

## VLPSA · 作者原始 Figure 3：真机执行与安全函数曲线

App source (HTML and JavaScript)

![VLPSA original Figure 3, Franka FR3 cluttered manipulation, dynamic obstacles and minimum Poisson safety function values](<https://arxiv.org/html/2609.22462v1/clutteranddyanmics.png>)

作者原图：Wilkinson et al., arXiv:2609.22462v1, Figure 3。[查看高清原图](<https://arxiv.org/html/2609.22462v1/clutteranddyanmics.png>)。图中展示了安全函数值、轨迹修正和真实机器人执行。

真机实验支持安全过滤器具有实际部署可行性，但必须正确理解理论与实验之间的界限。

**保证的对象是什么？**

在准确感知、正确几何覆盖、有效控制跟踪、约束可行并持续满足等前提下，CBF 可以保证所定义安全集合的前向不变性。

但真实系统仍会遭遇以下问题：传感器看不到的障碍物、抓取物体发生滑移、动态障碍物移动太快、执行器无法跟踪目标速度，以及离散感知和安全场更新之间的延迟。

尤其当实际机器人采用力矩或位置控制，而安全证明建立在理想速度控制模型上时，必须验证底层控制跟踪误差是否足够小。

因此，论文展示的是**具有条件化理论保证的几何安全控制框架及真机验证**，而不是对所有物理风险均成立的无条件安全认证。

## 十、工程实现：如何把 CBF 接入一个现有 VLA/WAM 系统？

对于已有的 Flow Matching 动作生成策略，可以设计如下分层执行管线。

VLA + CBF + World Model 的研究型控制架构

**视觉 + 语言 + 本体状态 + Memory**

**VLA / WAM 生成动作块**

给出名义任务动作

**几何安全模块**

占据图、FK、全身及附着物几何

**CBF-QP 过滤器**

最小动作修改与控制约束

**安全动作执行 + 真实状态反馈**

**World Model / 任务规划器**

检测名义计划长期受阻，必要时重新规划

教学综合架构，非 VLPSA 或 WBAG 已完整实现的联合方法。

### 10.1 控制频率如何设计？

如果 VLA 以 10 Hz 生成动作块，底层机器人以 100–200 Hz 执行控制，就不应只在 VLA 重新推理时检查安全约束。

可以在每个高频控制周期读取最新关节状态，更新当前控制点位置，计算 CBF 约束，再生成经过过滤的控制输入。

但要注意，较慢的障碍物感知仍可能成为整个系统的瓶颈。高频 QP 不能修复过期或错误的占据图。

### 10.2 Action Chunk 被修改后，世界模型会遇到什么问题？

假设 VLA 原来计划执行：

$$
A_t=[a_t,a_{t+1},\ldots,a_{t+H-1}]
$$

但 CBF 实际执行了：

$$
\tilde A_t=[\tilde a_t,\ldots,\tilde a_{t+H-1}]
$$

显然：

$$
\tilde A_t\neq A_t
$$

如果世界模型仍然根据名义动作 $A_t$ 预测未来，而不是根据实际执行的 $\tilde A_t$ 更新状态，就可能出现人为制造的预测误差。

这对动作块验证器尤其重要：

$$
\hat z_{t+k}=F_\psi(z_t,A_{t:t+k-1})
$$

应当根据实际控制接口的定义，使用执行记录、经过过滤的控制命令或真实测量状态进行一致性建模。

否则，CBF 的正常干预可能被世界模型误判为环境动力学异常。

### 10.3 如何判断何时需要任务级重规划？

可以定义一个安全过滤干预量：

$$
\boxed{
I_t=\|\tilde a_t-a_t^{\mathrm{nom}}\|_W
}
$$

以及最近窗口的累计干预量：

$$
\bar I_t=
\frac1K\sum_{j=0}^{K-1}I_{t-j}
$$

当连续多个周期出现较大干预时，可以向高层策略提供“名义路径持续受到安全过滤”的反馈，让其生成新的路径或任务计划。

这里的 $I_t$ 是**动作修改幅度**，并不是危险概率。大幅修改有时意味着原计划不安全，有时仅意味着控制接口和尺度设置不合理。

因而仍需要通过实验校准其诊断意义。

## 十一、科研实验：如何证明安全过滤真正有效？

建议在一个固定 VLA checkpoint 上进行对照，不修改预训练策略参数，仅改变控制执行层。

| 实验配置 | 受保护几何 | 研究问题 |
|--------|--------|--------|
| A：原始 VLA | 无额外过滤 | 基础任务成功率和碰撞率 |
| B：末端 CBF | 夹爪或末端包络 | 仅保护末端是否足够 |
| C：全身 CBF | 所有机械臂连杆 | 能否消除连杆碰撞 |
| D：全身 + 附着物 CBF | 连杆及抓取物体 | 能否减少物体搬运碰撞 |
| E：D + 高层重规划 | 动态调整任务路径 | 能否减少安全过滤导致的停滞 |

应固定任务、初始状态、障碍物布局、控制频率及机器人动作限制，使用配对随机种子评估。

除了任务成功率，还需要记录无碰撞率、安全成功率、碰撞最小距离、CBF 约束违反次数、QP 不可行次数、干预幅度、控制延迟及实际轨迹与名义轨迹之间的差异。

最有价值的实验之一是**感知不确定性压力测试**：人为增加障碍物定位误差、深度感知延迟、抓取物体滑移和短暂遮挡，观察安全过滤性能如何退化。

这可以区分理想模型下的数学安全性质与真实系统中的鲁棒性。

## 十二、常见误区与理论边界

**误区一：使用 CBF 就能绝对避免碰撞。** 不成立。安全保证依赖状态估计、动力学、几何模型、控制可行性和时间连续执行等条件。

**误区二：CBF 可以替代任务规划器。** CBF 主要限制不安全动作，通常不会主动推导复杂的绕障路径或任务级替代方案。

**误区三：末端安全意味着机器人整体安全。** 机械臂连杆、手腕、抓取物体和其他本体都必须根据风险需求纳入几何模型。

**误区四：所有接触都应该被禁止。** 抓取、推动、插入等任务需要有意接触。安全模型必须区分任务允许的接触与无意碰撞，否则可能阻止任务完成。

**误区五：控制器运行频率高，就说明动态避障足够快。** 动态安全还受限于传感器刷新、障碍物速度估计、地图更新和执行器响应时间。

## 十三、课后思考题

**题目 1（数学推导）**

设一维安全裕度：

$$
h=x-x_{\mathrm{obs}}-0.05
$$

当前机器人位置 $x=0.36\ \mathrm m$，障碍物位置 $x_{\mathrm{obs}}=0.30\ \mathrm m$，障碍物以 $0.04\ \mathrm{m/s}$ 向机器人移动，$\kappa=4\ \mathrm{s^{-1}}$。

请计算当前允许的最小机器人速度，并判断名义速度 $-0.08\ \mathrm{m/s}$ 是否满足 CBF 约束。

**题目 2（科研设计）**

如果你已经拥有一个能够验证 VLA 动作块预测误差的世界模型，现在增加 CBF 安全过滤，会使实际执行动作偏离原始动作块。

请设计一个对照实验，判断世界模型预测误差增加究竟来源于 CBF 的正常动作修正、环境真实扰动，还是世界模型本身预测不准。

要求明确三类变量的控制方式，以及如何防止验证器对正常安全干预误触发重规划。

## 十四、参考文献

1. Ames, A. D. et al. *Control Barrier Functions: Theory and Applications*\. ECC, 2019. [CBF 理论综述](<https://arxiv.org/abs/1903.11199>)
2. Ames, A. D. et al. *Control Barrier Function Based Quadratic Programs for Safety Critical Systems*\. IEEE Transactions on Automatic Control, 2017. [CBF-QP 经典论文](<https://arxiv.org/abs/1609.06408>)
3. Wilkinson, M. et al. *VLPSA: Vision-Language-Poisson-Safe Actions for Full-Body Safety of Learned Policies*\. arXiv, 2026-09-18. [完整论文与原始图表](<https://arxiv.org/html/2609.22462>)
4. Zhen, S. et al. *WBAG: A Whole-Body and Attached-Geometry Safety Framework for Vision-Language-Action Manipulation*\. arXiv, 2026-10-01. [论文链接](<https://arxiv.org/abs/2610.01083>)
5. Luo, J. et al. *SafeStage: Evaluating Safety Before, During, and After Vision-Language-Conditioned Robot Manipulation*\. arXiv, 2026-09. [延伸阅读：操作安全评估基准](<https://arxiv.org/abs/2609.21223>)

---

**一句话总结：** CBF 将机器人安全要求转化为实时可优化的数学约束，使冻结的 VLA 在执行过程中能够对危险动作进行最小修改；而从末端保护扩展到全身与抓取物体几何，是实际机器人部署中不可忽略的一步。
