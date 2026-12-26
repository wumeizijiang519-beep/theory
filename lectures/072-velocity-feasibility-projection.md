# 第072讲｜速度可行域与跨本体动作投影

2026-12-27 · 难度 4/5 · 机器人运动控制 / VLA / WAM

前置：第003讲 Jacobian、第050讲 TOPP、第057讲跨本体重定向。今天不重复整条运动学树或路径时间参数化，而研究单个控制周期内：给定机器人当前姿态与关节约束，怎样把策略期望动作变成最接近且可执行的命令？

## 1 实际瓶颈：换了机械臂，策略动作却失真

策略输出的末端速度可能语义正确，却因关节速度、限位或奇异姿态而无法实现。常见方案是伪逆 IK 后逐关节裁剪；裁剪虽然限制各关节，却会改变末端运动方向。插接任务尤其怕无意的侧向偏移。用有界最小二乘直接优化末端跟踪误差，能够在同一组关节约束内找到更好的局部解，无需重训 VLA，也不需要额外示教。值得用在跨本体部署、近限位或高饱和率的动作块；若动作始终远离约束，阻尼伪逆通常足够。它不是碰撞或力控安全的替代品。

## 2 热点事件 → 理论机制 → 科研启示

2026-12-19，北京人形全球生态伙伴大会连线中试平台，天轶轮臂机器人演示部件装配。中国青年报于12-20报道芯片插入、螺丝放置及电池安装等工序 [1]。2026-12-23，路透报道欧洲机器人企业推进工厂合作、测试长时间部署 [2]。前者是公开报道的演示，后者含企业部署计划；均不能据此推定无人干预成功率、周期或安全性。研究启示：装配不只要求策略识别目标，还要求每周期动作方向可实现。先用公开模拟器或日志测量饱和和跟踪偏差，再讨论是否增加学习模块。本文不声称上述厂商使用本讲算法。

## 3 理论起源与学术谱系

1985年 Tsuneo Yoshikawa 提出机器人可操作度 [3]，以 Jacobian 描述末端局部运动能力；真实执行器具有逐轴速度约束，因此关节速度盒经线性映射形成任务空间多面体。2001年 Jihong Lee 将可操作多面体用于多臂协作速度空间分析 [4]。近年的跨本体学习则把几何约束接入通用动作生成。

公开合作关系（共五名人物，非师承推断）：Yoshikawa 与 Shigeo Kiriyama 于1985年共同发表 Four Joint Wrist Mechanism for Robot Manipulators，均署名京都大学工学部 [5]；Yunpeng Wang、Yichao Cao、Zhongze Wu 是 EmbodiX 共同贡献作者，均署名中南大学人工智能学院 [6]。这两组是论文署名证实的合作关系；没有证据表明两组存在直接师承，不作此推断。

## 4 数学：由速度盒得到可行域

令关节位置 $q\in\mathbb R^n$，末端速度 $v\in\mathbb R^m$，Jacobian $J(q)\in\mathbb R^{m\times n}$。在局部线性化下：

$$v=J(q)u,\qquad u=\dot q.$$

以纯旋转关节和末端平移任务为例，$q$ 单位 rad，$u$ 为 rad/s，$v$ 为 m/s，$J$ 为 m/rad。若包含角速度，需以特征长度（m）缩放旋转分量或使用有单位的权重矩阵，不能直接把 m/s 和 rad/s 混加。

第一步，采样周期 $\Delta t$（s）内用一阶积分限制位置，并与额定速度约束取交集。$\delta$ 是关节位置安全余量（rad），$\bar u$ 是正速度上限（rad/s）：

$$l_i=\max\left(-\bar u_i,\frac{q_{i,\min}+\delta_i-q_i}{\Delta t}\right),$$

$$h_i=\min\left(\bar u_i,\frac{q_{i,\max}-\delta_i-q_i}{\Delta t}\right).$$

必要时再与上一周期速度加减 $a_{i,\max}\Delta t$ 的区间求交，限制加速度。若任一 $l_i>h_i$，可行集合为空，应进入已定义的停止或恢复逻辑，而非继续求解。

第二步，定义局部速度多面体：

$$\mathcal V(q)=\{Ju:l\le u\le h\}.$$

它是凸集；若记 $c=(l+h)/2$，$r=(h-l)/2$，可写成 $Jc+\sum_i J_{:i}r_i z_i$，其中 $|z_i|\le1$。每个关节对应一条生成线段，线段的 Minkowski 和构成可行域。与基于二范数球的可操作椭球不同，这里保留真实的逐轴非对称限制。

第三步，沿单位方向 $d$ 的支持函数可以逐关节独立最大化：

$$\begin{aligned}H(d)&=\max_{l\le u\le h}d^TJu\\&=d^TJc+\sum_i r_i|d^TJ_{:i}|.\end{aligned}$$

$H(d)$ 是沿 $d$ 的最大投影，不是保持方向 $d$ 不变的最大速度；后者需额外施加 $Ju=\alpha d$。支持函数可用于快速筛查，不能单独证明目标动作可行。

第四步，将期望动作 $v_d$ 投影至可行域。给定正定任务权重 $W$ 和非负阻尼 $\lambda$：

$$u^*=\arg\min_{l\le u\le h}\frac12(Ju-v_d)^TW(Ju-v_d)+\frac\lambda2\|u-u_0\|^2.$$

$u_0$ 是参考关节速度，通常取零或上一周期命令。无阻尼时，$Ju^*$ 是加权最近点；有阻尼时是跟踪和关节正则之间的折中。若 $W$ 无量纲且全为平移速度，$\lambda$ 单位为 m²/rad²。展开得二次规划：

$$P=J^TWJ+\lambda I,\qquad b=-J^TWv_d-\lambda u_0.$$

求解 $\min_u\tfrac12u^TPu+b^Tu$，有界最优点满足 $Pu+b-\mu_l+\mu_h=0$，以及 $\mu_l,\mu_h\ge0$、$\mu_{l,i}(u_i-l_i)=\mu_{h,i}(h_i-u_i)=0$。这解释了为什么单纯逐关节裁剪通常不是最优：$P$ 中非对角项耦合各关节。

## 5 数值算例：裁剪不等于最优投影

以下是公开教学用局部线性模型，非真实机械臂参数。令

$$J=\begin{bmatrix}1&1\\0&1\end{bmatrix},\quad v_d=\begin{bmatrix}0.6\\0.4\end{bmatrix},\quad |u_1|\le0.5,\ |u_2|\le0.2.$$

取 $W=I,\lambda=0$。无约束逆解为 $(0.2,0.4)$ rad/s，违反第二关节限制。裁剪后为 $(0.2,0.2)$；第二关节固定于0.2时，最小化 $(u_1+0.2-0.6)^2$ 得 $u_1=0.4$，仍在范围内。

| 方法 | 关节速度 rad/s | 末端速度 m/s | 二范数误差 m/s |
|:---|:---|:---|---:|
| 无约束逆解 | (0.2, 0.4) | (0.6, 0.4) | 0（不可行） |
| 逆解后裁剪 | (0.2, 0.2) | (0.4, 0.2) | 0.2828 |
| 有界最小二乘 | (0.4, 0.2) | (0.6, 0.2) | 0.2000 |

教学算例中误差减少29.3%，平方误差减少50%，但不能把这个结果外推为任务成功率提升。可行域四个顶点为 (-0.7,-0.2)、(0.3,-0.2)、(0.7,0.2)、(-0.3,0.2)，单位 m/s。期望速度位于多面体上方；最优点落在上边界，而不是简单缩小所有关节。

## 6 工程变量、算法与控制闭环

| 变量 | 单位/维度 | 数据来源或代码接口 |
|:---|:---|:---|
| q, u | rad, rad/s；n | 编码器 / joint state |
| J | m/rad；m×n（平移） | URDF + FK/Jacobian |
| v_d | m/s；m | 策略输出位移除以真实步长 |
| l, h | rad/s；n | 限位、速度、加速度预算 |
| e | m/s；m | J@u - v_d |
| $\Delta t$ | s | 控制器单调时钟 |

闭环示意（原创教学示意）：

~~~text
Camera + joint state -> VLA/WAM -> Cartesian intent
                                  |
URDF + encoder -> J(q), bounds -> bounded solver
                                  |
                         joint command -> servo
                                  |
                       new state + tracking log
                                  |
                      replan / slow down / stop
~~~

每周期先同步状态与时间戳，计算 J 和限位；求解带约束最小二乘；验证求解状态、输入有限性、限位、时延与独立碰撞/力监控；只有满足外部安全条件才交给控制器。记录原动作、实际命令及反馈。若策略输出动作块，逐周期重算 J 与约束，不能在块首求一次就假设后续可行。若连续高残差，回传策略重新规划或进入停止逻辑。不要将代码直接连接真机。

## 7 近期论文案例：EmbodiX

Wang 等，EmbodiX: Robot morphology bridges task intent and robot-native action for embodied intelligence，arXiv:2612.07456，2026-12-04首次提交，12-07修订 [6]。作者将机器人描述转换成分层结构表征，并使用共享意图空间、能力掩码及解析动作实现；训练语料包含110,602个结构配置（602个真实机器人描述、10,000个组合与100,000个有约束变体）。解析实现涉及 FK/IK、微分 IK 和关节限位投影。本讲的有界最小二乘是独立教学实现，不是对论文求解器的复刻。

| 论文报告的实验 | 无结构编码基线 | StrucENC | 绝对提升 |
|:---|---:|---:|---:|
| 6→7 DoF 末端空间零样本 | 8.1% | 44.8% | 36.7 pp |
| 7→6 DoF 末端空间零样本 | 5.2% | 20.1% | 14.9 pp |
| 36种未见夹爪组合 | 11.6% | 38.5% | 26.9 pp |

来源：论文第2.4节与图5；作者在相同转移设置下比较有无结构编码。另有真实机器人展示，但表中数值不能等同真机成功率。即使44.8%也意味着尚有大量失败，完整跨本体泛化远未解决。未核实官方代码与数据下载入口，不能声称可直接复现全论文。

[作者原文图5及结果（CC BY 4.0，见第2.4节）](https://arxiv.org/html/2612.07456v2)。图像未单独嵌入；上表为依据原文数据整理的教学表。

## 8 实践收益与成本

论文实测：上述提升归属于完整的结构条件化方法，不归属于本讲投影层。教学算例：同样的速度限制下，误差从0.2828降至0.2 m/s。待验证：局部投影能否减少动作块横向偏差、减轻 near-limit 失败、缩短任务墙时。额外代价是每周期计算 Jacobian 与求解优化；估计本节离线实验使用 CPU 即可，零 GPU-hours、零真实示教，实际 p50/p95 需测量。50 Hz 控制周期为20 ms，建议先把离线求解预算设为 p95 ≤2 ms（工程目标，不是实测）。若简单的全局缩放已经保方向且满足任务，优先采用缩放；若接触、动力学或碰撞主导，单靠速度域不足，应由独立约束控制器处理。

## 9 MVP：今天就能做的离线对照实验

公开入口：[SciPy lsq_linear](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.lsq_linear.html)；后续可换成 [MuJoCo](https://github.com/google-deepmind/mujoco) 的公开模型与 Jacobian。第一阶段使用上节合成 J 和随机目标速度，不需要下载数据。Python 3、NumPy、SciPy；输入 J:(2,2)、目标 V:(1000,2)、边界 l/h:(2,)；输出命令 U:(1000,2)、速度误差和耗时。安装：python -m pip install numpy scipy；将下列代码保存为 mvp.py，执行 python mvp.py。代码为离线教学，不调用硬件接口。

~~~python
import time
import numpy as np
from scipy.optimize import lsq_linear
J = np.array([[1., 1.], [0., 1.]])
h = np.array([.5, .2]); l = -h
rng = np.random.default_rng(72)
V = rng.uniform(-.8, .8, (1000, 2))
V[0] = [.6, .4]

def baseline(v):
    return np.clip(np.linalg.pinv(J) @ v, l, h)

def scale(v):
    u = np.linalg.pinv(J) @ v
    a = min(1., np.min(h / np.maximum(abs(u), 1e-12)))
    return a * u

def projected(v):
    res = lsq_linear(J, v, bounds=(l, h), tol=1e-10)
    if not res.success:
        raise RuntimeError('solver failed')
    return res.x

for name, fn in [('clip', baseline), ('scale', scale),
                 ('project', projected)]:
    errors, times, U = [], [], []
    for v in V:
        t = time.perf_counter_ns()
        u = fn(v)
        times.append((time.perf_counter_ns()-t)/1e6)
        assert np.all(u >= l-1e-9) and np.all(u <= h+1e-9)
        U.append(u); errors.append(np.linalg.norm(J@u-v))
    print(name, 'first', U[0], 'mean error', np.mean(errors),
          'p50/p95 ms', np.percentile(times, [50,95]))
~~~

本次已在教学环境运行上述1000条目标：裁剪、缩放、投影的平均误差分别为0.3063、0.2963、0.2509 m/s；p50/p95分别约0.020/0.048、0.022/0.039、0.749/1.420 ms。投影相对裁剪平均误差降低18.1%；仅是当前 CPU 的离线计时，不代表机器人端实时性能。其余种子和仿真尚未运行。

对照公平性：三组使用相同 J、目标、速度边界和随机种子；全局缩放只适用本例对称且含零的边界。另加入带阻尼裁剪与同阻尼有界求解作为配对消融，避免把正则化收益归给约束。对每个目标配对记录误差、方向夹角（零速度单独处理）、饱和比例及延迟；报告均值与按目标配对 bootstrap 的95%置信区间。验收：第一例投影误差为0.2，全部命令在边界内，平均误差不高于裁剪与缩放（浮点容差1e-8），测得延迟满足预算才考虑进入仿真。上述平均误差比较是无阻尼凸优化的理论预期，并非真机指标。用种子72至76重复。建议先在仿真测试位置限位、随机姿态、近奇异及目标突变；用相同起始状态和指令，比较成功率、最大跟踪误差、p95、墙时，并记录碰撞与超限事件。真机只在受控环境、人工监督、独立急停与厂商规定限制下进一步验证。出现求解失败、状态过期、非有限值、外部安全告警即停止，不自动放宽限位。排查顺序：坐标系/单位→关节顺序→J有限差分验证→边界可行性→求解时延→实际反馈。建议预算为一台普通 CPU、1000条合成目标，每组耗时需实测；不需 GPU。

## 10 常见误区、课后题与行动

误区一：可操作度大就等于所有方向都快。标量不能表达非对称关节限制。误区二：可行速度保证未来轨迹可行。局部线性近似随姿态变化，必须闭环更新。误区三：QP 就等于安全控制。速度约束不包含碰撞、接触力、制动距离或底层跟踪误差。误区四：投影一定提升成功率。它可能改变动作方向或使策略分布偏移，需任务级评估。

课后题：(1) 对本讲 J 和对称边界，计算 $d=(1,0)^T$ 的支持函数。(2) 若目标改为 (0.6,0.4)，要求保持方向不变，求最大可行缩放系数。(3) 增加 $u_0$ 与阻尼后，为什么投影误差不一定最小？参考：(1) 0.7 m/s；(2) 0.5（第二关节限制），第一关节可行；(3) 目标函数增加了关节偏好项，不再只最小化末端误差。

今天可以直接做什么：先跑离线代码，保存三组跟踪误差和延迟；再把合成 J 替换为公开仿真模型的 Jacobian，观察大残差是否集中于关节限位和奇异姿态。若缩放已能满足精度与时延，就不要增加优化模块。

## 11 参考文献与进度

[1] 中国青年报，2026-12-20，[北京人形中试验证平台已实现“机器人造机器人”](https://finance.sina.com.cn/jjxw/2026-12-20/doc-inkeufkp9735006.shtml)。

[2] Reuters，2026-12-23，[Europe bets on factory know-how in AI robot race against US, China](https://www.reuters.com/world/china/europe-bets-factory-know-how-ai-robot-race-against-us-china-2026-12-23/)。

[3] T. Yoshikawa, Manipulability of Robotic Mechanisms, IJRR, 1985. [DOI](https://doi.org/10.1177/027836498500400201)。

[4] J. Lee, Velocity workspace analysis for multiple arm robot systems, Robotica, 2001. [DOI](https://doi.org/10.1017/S0263574700003179)。

[5] T. Yoshikawa and S. Kiriyama, Four Joint Wrist Mechanism for Robot Manipulators, 1985. [DOI](https://doi.org/10.9746/sicetr1965.21.533)。

[6] Y. Wang et al., EmbodiX, arXiv:2612.07456v2, 2026. [原文](https://arxiv.org/abs/2612.07456)。

进度：第072讲，属于071–080阶段；仓库已有001–071编号，下一讲073。061–070合订已存在，本期不重复合订。主题去重以仓库文件名及057讲正文核查为依据；未逐篇复核全部历史正文。
