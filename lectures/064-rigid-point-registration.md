# 第064讲｜三维点轨迹的刚体配准与鲁棒位姿估计

2026-12-16 · 具身智能理论学习 · 难度 4/5

前置：SE(3)（002）、等变性（040）、手眼标定（060）。

## 1. 工程瓶颈：预测了未来点，如何得到可信位姿？

视频世界模型能够预测物体未来运动，但一个看似合理的三维轨迹可能包含深度错误、遮挡和错误对应。若直接用所有点求位姿，少量错误点就可能带来厘米级偏差。今天学习带对应关系的刚体最小二乘配准（Kabsch/SVD）与鲁棒迭代重加权（IRLS），将其作为 WAM、VLA 预测的低成本几何诊断模块，而非替代完整操作策略。只有物体近似刚性、点对应可靠且分布充分时，才适合用单一刚体变换概括运动。实验只需 CPU，不必重训 VLA。

## 2. 热点事件 → 理论机制 → 科研启示

12 月 14 日提交的 Track Action Model（TAM，KAIST AI 与 Queen Mary University of London）把预训练三维点追踪器改为语言条件下的未来运动预测器，并以动作头读取运动潜变量与初始几何。作者利用 40,000 条合成示教联合训练；论文 Figure 5 使用 Kabsch 从预测点还原最终物体位姿。其主策略是学习式动作读取，并非直接执行 Kabsch 位姿。[论文全文](https://arxiv.org/html/2612.22942v1)；[作者 Figure 1](https://arxiv.org/html/2612.22942v1/architecture.png)；[项目主页](https://cvlab-kaist.github.io/TAM)。原图已在线核对，下载受限，存档保留链接。

科研启示：先测试预测点是否符合刚体约束，再判断是否需要训练更强的动作头；点预测精度不等于抓取位姿精度。该论文为预印本，实验是作者报告，尚非独立复现。

## 3. 理论起源与学术谱系

1987 年，K. S. Arun、Thomas S. Huang、Steven D. Blostein（论文均署名伊利诺伊大学 Coordinated Science Laboratory）共同发表三维点集 SVD 最小二乘配准方法。[IEEE 原文入口](https://doi.org/10.1109/TPAMI.1987.4767965)。2026 年，Jini Yang 与 Chenglin Cui 共同参与 TAM，将密集运动预测与机器人动作学习关联。上述五人关系以公开共同作者和署名为依据，不推断导师关系。经典配准与学习式轨迹预测之间是方法联系，不代表直接师承。

## 4. 数学推导：加权刚体配准

设初始点与预测终点为 $p_i,q_i\in\mathbb R^3$（单位 m），权重 $w_i\geq0$ 且总和为正。假设点属于同一刚体，求解：

$$\min_{R\in SO(3),\,t\in\mathbb R^3}\sum_i w_i\|Rp_i+t-q_i\|^2.$$

第一步，令 $\alpha_i=w_i/\sum_j w_j$，计算加权质心 $\bar p=\sum_i\alpha_i p_i$ 与 $\bar q=\sum_i\alpha_i q_i$。对平移求导并令梯度为零：

$$t^*=\bar q-R\bar p.$$

第二步，令 $x_i=p_i-\bar p,\ y_i=q_i-\bar q$。代回目标，利用旋转保持范数，将优化化为最大化交叉项：

$$\max_{R\in SO(3)}\operatorname{tr}(RH),\quad H=\sum_i\alpha_i x_i y_i^\top.$$

第三步，作奇异值分解 $H=U\Sigma V^\top$。迹的循环不变性给出 $\operatorname{tr}(RH)=\operatorname{tr}(V^\top RU\Sigma)$。由于 $V^\top RU$ 为正交矩阵，按奇异值大小最大化对角项，并约束 $\det R=1$：

$$R^*=V\operatorname{diag}(1,1,\det(VU^\top))U^\top.$$

最后以 $t^*=\bar q-R^*\bar p$ 恢复平移。行列式修正避免将镜像反射误认为物理旋转。

### 4.1 几何退化

若所有点共线，绕该直线的旋转不可辨识。非共线的三个正确匹配点在无噪声条件下原则上可以确定刚体位姿，因此平面点并不必然退化。可检查中心化源点的加权协方差 $C=\sum_i\alpha_i x_ix_i^\top$，若第二大特征值接近零，应拒绝完整姿态估计。阈值需考虑尺度与噪声；此外还须检查目标点、匹配置信度及最终残差。

### 4.2 鲁棒估计：Huber 损失与 IRLS

对残差范数 $e_i=\|Rp_i+t-q_i\|$ 使用 Huber 损失：

$$\rho_\delta(e)=\begin{cases}e^2/2,&e\le\delta\\\delta(e-\delta/2),&e>\delta.\end{cases}$$

其影响函数为 $\psi(e)=\min(e,\delta)$（$e\ge0$）。迭代重加权令 $w_i=\psi(e_i)/e_i=\min(1,\delta/e_i)$，零残差取权重 1。固定权重求解一次 SVD，再更新残差，重复至收敛或达到迭代预算。该方法减少异常点的影响，但不保证全局最优；错误匹配占多数、对称物体身份混淆时仍可能失败。

## 5. 数值算例与工程接口

一个点距旋转中心 100 mm，姿态误差 10° 时，位置偏差为 $2(100)\sin(5^\circ)=17.43$ mm。因而只有质心位置正确仍可能抓偏。对小角度，误差近似为半径乘弧度。

| 变量 | 代码或传感器 | 形状与单位 |
|---|---|---|
| $P,Q$ | RGB-D 反投影、点轨迹预测 | N×3，m |
| $w,e$ | 可见性及残差 | N，无量纲 / m |
| $H,C$ | 交叉协方差、源点协方差 | 3×3，m² |
| $R,t$ | 物体相对位姿 | 3×3 / 3，m（平移） |
| $\delta$ | Huber 尺度 | m |

若 $z$ 为光轴深度，像素反投影是 $p_c=zK^{-1}[u,v,1]^\top$；再用外参变换到机器人基座。源点和目标点必须有相同坐标约定及物理单位。若物体上已定义抓取位姿 $T_{og}$，则候选末端位姿为 $T_{bg}=T_{bo}T_{og}$。关节可达性、接触、抓取方式和碰撞仍需独立检查。

## 6. 最小可复现实验（MVP，已运行）

Python 3.10+，安装 NumPy（`pip install numpy`）。构造 100 个三维点，真实旋转 30°、平移 [80,-20,30] mm，添加 1 mm 标准差噪声，另对 20 个点施加约 96 mm 的一致错误位移。比较普通 SVD 和 10 次 Huber 重加权，使用相同输入、初值和噪声。代码可保存为 `audit.py`：

```python
import numpy as np
rng = np.random.default_rng(7)
P = rng.uniform(-.05, .05, (100, 3))
a = np.deg2rad(30)
R0 = np.array([[np.cos(a), -np.sin(a), 0],
               [np.sin(a), np.cos(a), 0], [0, 0, 1]])
t0 = np.array([.08, -.02, .03])
Q = P @ R0.T + t0 + rng.normal(0, .001, P.shape)
Q[:20] += np.array([.08, -.05, .02])

def fit(p, q, w):
    w = w / w.sum()
    pc, qc = w @ p, w @ q
    H = (p-pc).T @ (w[:,None]*(q-qc))
    U, s, Vt = np.linalg.svd(H)
    V = Vt.T
    D = np.diag([1, 1, np.linalg.det(V @ U.T)])
    R = V @ D @ U.T
    return R, qc-R@pc, s

w = np.ones(len(P))
for i in range(11):
    R, t, s = fit(P, Q, w)
    e = np.linalg.norm(P@R.T+t-Q, axis=1)
    if i in (0,10):
        ang = np.rad2deg(np.arccos(np.clip(
            (np.trace(R@R0.T)-1)/2, -1, 1)))
        print(i, round(1000*np.linalg.norm(t-t0), 3),
              round(ang, 3), round(1000*np.median(e[20:]), 3))
    w = np.minimum(1, .003/np.maximum(e, 1e-12))
```

本期 CPU 实际输出（单次合成实验）：

| 方法 | 平移误差 mm | 旋转误差 ° | 内点残差中位数 mm |
|---|---:|---:|---:|
| 普通 SVD | 19.243 | 2.519 | 19.393 |
| Huber IRLS | 0.920 | 0.257 | 1.669 |

平移误差下降约 95.2%；这是已知真值下的合成实验，不是真机成功率。代码使用已知内点索引计算诊断指标，实际部署不得依赖这个索引。算力复杂度每轮约 O(N)，外加固定大小 SVD；未测 p95。实际日志建议先抽取 20–50 条轨迹，每帧 100–1000 点，Huber 尺度从传感器噪声的 2–3 倍开始。公开仿真入口：[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[MuJoCo](https://github.com/google-deepmind/mujoco)。以仿真物体真值位姿生成点对应并加入遮挡，作为下一步实验；本期未运行仿真或真机。

## 7. 实践收益与成本：TAM 论文案例

论文 Table 3 在同一架构及合成数据的零样本目标选择实验中，单动作监督成功 5/20（25%），两阶段监督 11/20（55%），持续联合点轨迹与动作监督 19/20（95%）。样本少，不等同于通用性能。

Table 9 的 LIBERO-PRO Position 条件（每组 500 次）：FasterWAM 7.0%、GAM 4.0%、TAM 50.8%。Spatial 原始条件分别为 97.4%、97.8%、98.0%。TAM 与 GAM 使用 RGB-D，其他比较方法使用 RGB；模型、预训练、执行窗口及计算预算不完全相同，不能归因于 Kabsch。

附录 I 显示：基于预测轨迹的 Kabsch 加学习残差，抓取旋转误差 38.3°；完整学习动作头为 14.9°；真值轨迹的 Kabsch oracle 为 4.0°。这说明噪声轨迹与动作读取机制均是瓶颈。附录 J：单张 GH200 上 TAM 整段预测约 4.9 s，其他闭环方法单次调用不超过 0.6 s；TAM 当前是开环执行，不应被宣传为高频闭环策略。LIBERO 适配采用 8 张 GH200、1500 步，总 GPU-hours 未核实。来源：[正文及附录](https://arxiv.org/html/2612.22942v1)。

## 8. 公平实验与控制闭环

教学闭环（非 TAM 原部署）：初始 RGB-D → 预测点轨迹 → 分割同一刚体并检查对应 → SVD/IRLS 估计位姿与残差 → 任务约束及独立安全检查 → 执行短前缀 → 新观测再验证；异常时暂停或回退至经过验证的安全流程。

| Baseline | 改动 |
|---|---|
| A | 质心平移，保持原姿态 |
| B | 普通 SVD |
| C | B + Huber IRLS |
| D | 学习式轨迹到动作头 |

固定预测器、点掩膜、评测初态、动作执行窗口和真实交互预算；额外报告等墙时结果。B/C 先用完全相同的点轨迹比较位姿误差、残差、拒绝率与 p95；然后在仿真中比较闭环成功率。D 另报告数据及训练开销。以 3 个种子、每个条件至少 50 个配对初态作冒烟评估；正式实验给出置信区间。建议开发验收：仿真留出集的平移和旋转误差均下降，正常样本不明显退化，无新增碰撞；具体误差公差按任务设定。若只有平移、且姿态已知，A 更简单，不必引入 IRLS。

故障排查依次检查：深度单位和外参方向；点身份及时间戳；点集几何退化；遮挡与异常点占比；Huber 尺度及迭代停止条件。残差小不能证明物体身份正确，也不保证机器人能执行该位姿。真机应独立执行限位、速度、碰撞及急停策略。

## 9. 课后题与今日行动

1. 三个不共线点与三个共线点，哪组能确定完整刚体变换？答：非共线组；共线组存在绕线旋转自由度。
2. 残差为 30 mm、Huber 尺度为 3 mm，IRLS 权重是多少？答：0.1。
3. 预测点拟合残差很小，是否说明抓取一定成功？答：否；身份、接触、运动可达性和碰撞可能仍有问题。

今天先运行上述 CPU 脚本，再给现有轨迹预测日志增加 `registration_residual`、`pose_error`（有真值时）和 `valid_geometry`。先证明几何诊断能区分失败，再尝试复杂模型或重新训练。

## 10. 参考文献与进度

- Arun, Huang & Blostein, 1987. [Least-Squares Fitting of Two 3-D Point Sets](https://doi.org/10.1109/TPAMI.1987.4767965).
- Yang et al., 2026-12-14. [Track Action Model](https://arxiv.org/abs/2612.22942).
- [NumPy SVD 文档](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html).

第061–070讲周期：4/10；下一讲065。已按历史索引检查001–063讲标题，本期聚焦有对应点的鲁棒配准，与060讲手眼外参估计区分；历史正文部分缺失，不能排除局部知识交叉。
