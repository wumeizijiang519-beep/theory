# 第075讲｜等变 Koopman 动力学：用对称性减少机器人强化学习的数据需求

2026-12-31｜难度：4/5｜前置：线性代数、最小二乘、第012讲潜在动力学、第040讲等变性、第008讲优势函数。

## 1. 实际瓶颈与适用场景

足式机器人在仿真中只练习向右推门，换成向左推门就失败；或者只训练左腿故障下的策略，却需要应对右腿故障。若机械结构、动力学和任务在镜像变换下确实等价，这种额外采样可能是浪费。本讲从动力学预测而非直接动作网络出发，利用固定非线性特征和线性回归构造等变模型，作为 RL critic 的训练期辅助信息。收益可能是更少的交互样本、更低的训练时间和更可靠的镜像泛化；若简单线性模型或镜像增强已足够，不必引入 Koopman 模型。

## 2. 热点事件 → 理论机制 → 科研启示

2026-12-29，Evelyn D'Elia 等提交 eRFFKooP 预印本（[arXiv:2612.46728](https://arxiv.org/abs/2612.46728)，[原文 Figure 1](https://arxiv.org/html/2612.46728v1/erffkoop_diagram_new.png)）。研究将等变随机傅里叶特征、带控制输入的 EDMD 和对称 PPO 结合，预测表征只供 critic 使用，部署仅运行 actor。启示：可以先利用已有 rollout 验证动力学预测是否受益于结构先验，再考虑集成 RL；不要把模型预测精度直接等同于策略成功率。论文为作者报告的预印本结果，非独立复现。

## 3. 理论起源与学术谱系

1931 年 Koopman 将非线性系统的状态演化转为观测函数空间中的线性算子。2015 年 Matthew O. Williams、Ioannis G. Kevrekidis、Clarence W. Rowley 共同发表 EDMD 论文，通过快照数据估计算子（[原始论文](https://arxiv.org/abs/1408.4408)，DOI: 10.1007/s00332-015-9258-5）。三人合作由作者署名和 Princeton 机构信息核实。2007 年 Ali Rahimi 与 Benjamin Recht 共同提出随机特征核近似（[NeurIPS 原文](https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)）。上述五人为已核实的共同作者关系，不推断导师关系；两条路线在核化动力学建模中汇合。

## 4. 逐步数学推导

### 4.1 从非线性状态到线性观测演化

设离散系统 $x_{t+1}=f(x_t)$，标量观测函数 $g$。Koopman 算子定义为

$$\mathcal K g(x)=g(f(x)).$$

对任意常数 $a,b$ 和函数 $g_1,g_2$，有 $\mathcal K(ag_1+bg_2)=a\mathcal Kg_1+b\mathcal Kg_2$。因此即使 $f$ 非线性，算子仍是线性的；代价是函数空间通常无限维。选取有限特征 $z=\psi(x)\in\mathbb R^m$，对带输入系统使用近似模型

$$z_{t+1}\approx Az_t+Bu_t.$$

这不是一般非线性受控系统的精确等价表达；若动作与状态强耦合，需要加入交互特征或双线性模型。

### 4.2 随机傅里叶特征（RFF）

对 RBF 核 $k(x,y)=\exp(-\|x-y\|^2/(2\sigma^2))$，取 $\omega_j\sim\mathcal N(0,\sigma^{-2}I)$。由高斯特征函数，有

$$\mathbb E_\omega[\cos(\omega^T(x-y))]=k(x,y).$$

利用余弦差公式，令

$$\psi(x)=D^{-1/2}[\cos(\Omega x);\sin(\Omega x)],$$

则 $\psi(x)^T\psi(y)$ 是该核的 Monte Carlo 近似。$D$ 是频率数，$\Omega\in\mathbb R^{D\times n}$，固定后无需训练编码器。工程上先按物理量缩放输入，避免混用 rad、m/s、Nm。

### 4.3 EDMD 带控制输入的岭回归

按行堆叠 $N$ 个转移：$X=[Z,U]\in\mathbb R^{N\times(m+d_u)}$，目标 $Y=Z^+\in\mathbb R^{N\times m}$。令 $W=[A,B]^T$，最小化

$$L(W)=N^{-1}\|XW-Y\|_F^2+\lambda\|W\|_F^2.$$

令梯度为零：$X^TXW/N-X^TY/N+\lambda W=0$，所以

$$W=(X^TX/N+\lambda I)^{-1}X^TY/N.$$

代码使用 solve 或 QR/SVD，不显式求逆。设 $p=m+d_u$，形成 Gram 矩阵约需 $O(Np^2)$，稠密求解约 $O(p^3)$，并非特征任意增大都便宜。

### 4.4 镜像等变约束与群平均

设镜像作用 $S$ 于特征，$R$ 于动作，满足 $S^2=I,R^2=I$，且均为正交矩阵。物理镜像应同时变换状态、指令、动作、接触及环境。要求预测满足

$$AS=SA,\qquad BR=SB.$$

令 $T=\operatorname{diag}(S,R)$，列向量预测矩阵 $K=[A,B]$；约束为 $KT=SK$。任意矩阵可通过群平均投影：

$$K_{\rm eq}=\tfrac12(K+SKT).$$

验证 $K_{\rm eq}T=(KT+SK)/2=SK_{\rm eq}$。该投影是 Frobenius 度量下的正交投影，但不一定是原始非对称数据上的最优回归；在原始和镜像样本的对称数据目标下，岭回归唯一解自动等变。

若 $S=\operatorname{diag}(I_+,-I_-)$，则 $A$ 的奇偶交叉块为零，奇模态和偶模态可分开分析。对于一般机器人，反射可能是带符号的关节置换，而不是所有关节角取反。第040讲讨论策略和坐标等变性，本讲新增的是动力学算子估计及 critic 辅助训练。

## 5. 数值算例

令 $z=(x,x^2)^T$，镜像 $x\mapsto-x$，动作也变号，$S=\operatorname{diag}(-1,1),R=-1$。设无约束估计

$$K=\begin{bmatrix}0.9&0.3&0.2\\0.4&0.8&0.1\end{bmatrix}.$$

群平均后

$$K_{\rm eq}=\begin{bmatrix}0.9&0&0.2\\0&0.8&0\end{bmatrix}.$$

取 $x=0.5,u=0.1$，原模型预测 $(0.545,0.41)$，镜像输入预测 $(-0.395,-0.01)$；并不等于原预测的镜像 $(-0.545,0.41)$。投影后分别为 $(0.47,0.20)$ 和 $(-0.47,0.20)$，严格等变。它只证明结构一致，不证明该模型符合真实动力学，也不保证第二维永远等于第一维的平方。

## 6. 工程变量、算法与控制闭环

|变量|单位或维度|工程对应|
|---|---|---|
|$q,\dot q$|rad, rad/s；关节数|编码器、速度估计|
|$v,\omega$|m/s, rad/s|IMU 与浮基估计|
|$u$|按接口为 rad、Nm 等|目标位置或力矩命令|
|$z$|无量纲；$N\times m$|归一化状态的固定特征|
|$K$|$m\times(m+d_u)$|在线或分批更新的回归矩阵|
|$\Delta t$|s|控制器时间戳；50 Hz 对应 0.02 s|

训练闭环：actor 产生动作 → 仿真执行 → 收集 $(x,u,x^+)$ → 周期性拟合等变 EDMD → 预测特征供 critic → PPO 更新 actor/critic。部署闭环：传感器 → actor → 独立限幅与安全控制器 → 机器人 → 反馈。使用当前及过去可用数据，禁止将未来观测直接输入部署 actor。伪代码：初始化固定特征和镜像映射；每批 rollout 先检查时间对齐，再构造镜像样本、回归 $W$；critic 使用预测特征估计价值，actor 仅使用部署可得观测；定期记录镜像误差、一步和多步误差。模型不等于安全证明。

## 7. 近期论文：eRFFKooP 的实验与反例

作者在 CyberDog 2 的三类双足任务及 Go2 故障运动任务中评估。Table III 的推门成功定义为开门至少 60 度并通过，仿真每个方法五个种子，每个种子 10000 个环境。下列为作者均值（百分比），并非真机通过率。

|方法|原任务|镜像任务|OOD 镜像|
|---|---:|---:|---:|
|PPO|87.86|0.04|0.03|
|PPOeqic|42.07|42.42|27.21|
|SKooP|66.47|65.48|42.26|
|eRFF（无预测）|83.38|83.23|49.59|
|eRFFKooP|85.97|84.04|45.62|

相对 SKooP，镜像成功率增加 18.56 个百分点；但相对更简单的 eRFF，OOD 镜像成功率反而低 3.97 个百分点。不可把对称性的全部收益归因于 Koopman 预测。原文 VI-A2 报告在 stand dance 任务上比 SKooP 训练快约 10.7%（约 2 小时，单 A100）；PPOeqic 比 SKooP 快约 18.2%，说明更简单的方法也可能更省算力。真机 Go2 策略运行 50 Hz，台阶地形 Table V 每种方法仅一次遥操作运行，不能据此估计可靠性或摔倒率。来源：[原文 Figure 1、Table III–V](https://arxiv.org/html/2612.46728v1)。项目主页 [erffkoop.github.io](https://erffkoop.github.io/) 本次未能打开，未核实完整官方代码可用性。

## 8. 实践收益与成本

论文实测：上述训练和成功率结果仅在作者实验设置成立。教学实验：下节使用 80 个原始转移、17 维特征，CPU 即可，不耗 GPU-hours。待验证假设：等变预测若能降低 critic 误差，可能减少达到同等回报的交互数量；必须通过 RL 对照验证。若实际载荷、门铰链摩擦、地面坡度或电机性能破坏镜像对称，硬约束可能带来系统偏差。先试线性 ARX、镜像数据增强、等变 actor；只有检测到非线性预测和样本效率瓶颈才增加模型。

## 9. MVP：固定特征动力学回归

已实际执行以下 NumPy 合成实验，五个种子 75–79；并非复现论文训练。依赖 Python 3.10+、NumPy（`python -m pip install numpy`）。正向训练 80 个独立转移，动作均匀分布于 [-1,1]，观测噪声标准差 0.02；测试 2000 组正向及对应镜像状态，不加噪。状态 $x$、动作 $u$ 是归一化标量（无量纲），每次试验使用相同数据和频率；8 个随机频率，$Z$ 为 (80,17)，$X$ 为 (80,18)，$W$ 为 (18,17)。教学特征未乘 $1/\sqrt D$，故正则强度对应此缩放。

```python
import numpy as np

def trial(seed):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1.5, 8)
    def lift(x):
        a = x[:, None] * w
        return np.c_[x, np.cos(a), np.sin(a)]
    def step(x, u):
        return .8*x + .2*np.tanh(2*x) + .15*u
    x = rng.uniform(.05, 1, 80)
    u = rng.uniform(-1, 1, 80)
    y = step(x, u) + rng.normal(0, .02, 80)
    z, zp = lift(x), lift(y)
    X = np.c_[z, u]
    s = np.r_[-1, np.ones(8), -np.ones(8)]
    t = np.r_[s, -1]
    def fit(a, b):
        return np.linalg.solve(a.T@a/len(a) +
            .001*np.eye(a.shape[1]), a.T@b/len(a))
    W = fit(X, zp)
    We = fit(np.r_[X, X*t], np.r_[zp, zp*s])
    Wlin = fit(np.c_[x, u], y)
    p = rng.uniform(.05, 1, 2000)
    a = rng.uniform(-1, 1, 2000)
    def predict(x, u, model):
        if isinstance(model, str):
            return np.c_[x, u] @ Wlin
        return (np.c_[lift(x), u] @ model)[:, 0]
    out = []
    for model in ['linear', W, We]:
        pp = predict(p, a, model)
        pm = predict(-p, -a, model)
        out.append([np.sqrt(np.mean((pp-step(p,a))**2)),
            np.sqrt(np.mean((pm-step(-p,-a))**2)),
            np.sqrt(np.mean((pp+pm)**2))])
    return np.array(out)

r = np.array([trial(i) for i in range(75, 80)])
print('mean', r.mean(0))
print('sd', r.std(0, ddof=1))
```

|方法|正向 RMSE|镜像 RMSE|镜像一致性误差 RMS|
|---|---:|---:|---:|
|线性 ARX|0.02756|0.02756|0|
|普通 RFF-EDMD|0.00746|0.19696|0.19576|
|镜像增强 RFF-EDMD|0.00726|0.00726|约 0|

镜像 RMSE 的跨种子样本标准差分别为 0.00046、0.06882、0.00099。镜像增强模型相对普通 RFF 的镜像 RMSE 降低约 96.3%，相对线性 ARX 降低约 73.7%。这是刻意构造的严格对称、训练支持域偏置的合成问题；镜像样本并非新增真实采样。没有测量真实机器人成功率或推理延迟。此例镜像增强回归与硬约束回归等价，不代表论文完整算法的独立收益。

下一阶段使用 [MuJoCo](https://github.com/google-deepmind/mujoco) 与 [公开机器人模型](https://github.com/google-deepmind/mujoco_menagerie)，把 lift 输入替换为标准化关节状态、基座速度和任务指令；按 episode 划分，避免相邻转移泄漏。建议先收集 10000 条仿真转移、64 个频率，正则 $10^{-4}$ 至 $10^{-2}$，测试 1/5/20 步误差，增加镜像增强 MLP、等变 actor 无预测、等变 actor 加预测等对照；保持真实采样数、控制频率、网络参数量及评估环境一致，另报告相同墙时下结果。拟定验收目标：相同真实数据预算下镜像 RMSE 较简单基线降低 10%，ID 不恶化超过 5%，并且多步误差不发散；若不满足则不进入 RL。RL 阶段比较同等回报所需环境步数和 GPU-hours、成功率及 actor p50/p95 延迟。调试顺序：时间戳、关节置换与符号、标准化、镜像环境、数值条件数、长时预测。仅从离线和仿真开始；真机必须使用独立安全限制与监督，不主动制造硬件故障。

## 10. 常见误区与课后题

误区：Koopman 线性不意味着物理动力学线性；低一步误差不保证多步稳定；对称策略不一定高回报；训练增强不是新增物理数据；不能将故障侧的标签简单取反却不交换对应的关节和环境。

课后题：（1） 若奇偶子空间各 8 维，16×16 的 $A$ 有多少自由元素？（2） 若现实系统具有恒定侧向偏置，硬奇对称模型为何出现偏差？（3） 如何隔离 RFF 表征本身与 critic 预测的增益？参考答案：（1） 128 个；（2） 常数偏置破坏奇对称；（3） 比较同一等变 actor/critic 下当前 RFF 特征与预测 RFF 特征，固定真实数据、训练预算和测试协议。

## 11. 参考文献与进度

- Koopman, B. O. (1931). Hamiltonian Systems and Transformation in Hilbert Space. [DOI](https://doi.org/10.1073/pnas.17.5.315).
- Rahimi & Recht (2007). Random Features for Large-Scale Kernel Machines. [NeurIPS](https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html).
- Williams, Kevrekidis & Rowley (2015). A Data-Driven Approximation of the Koopman Operator: Extending Dynamic Mode Decomposition. [arXiv](https://arxiv.org/abs/1408.4408).
- D'Elia et al. (2026-12-29). Interpretable and Efficient Equivariant State Representations for Locomotion Policies. [arXiv](https://arxiv.org/abs/2612.46728).

第075讲完成，071–080 分组已完成 5/10。今天可以直接做什么：运行 MVP，再将 step 增加 0.03 常数偏置，观察对称约束失效的程度；在真实日志中先验证镜像假设，再决定是否用于 critic。核心思想：先把已知物理结构写进预测器，再让 RL 学习剩余未知部分。
