# 第060讲｜手眼标定与时空可观测性

2026-12-12 · 机器人视觉 / SE(3) / 真机部署 · 难度 4/5。前置：第002讲 SE(3)、第003讲 Jacobian、第011讲系统辨识。学习进度：051–060周期 10/10。

## 1. 实际瓶颈与实践价值

机械臂在图像中识别了正确物体，却始终抓偏几厘米；相机移动后策略性能骤降；同一物体在不同关节姿态下重建位置不一致。这时先检查坐标变换、手眼标定与时间同步，再考虑重训 VLA。传统几何标定只需 CPU 和少量位姿对，尤其适合使用深度、关键点或机器人坐标动作的系统；纯像素端到端 VLA 仍可能依赖固定视角，校准并不自动消除其分布偏移。

## 2. 热点事件 → 理论机制 → 科研启示

2026-12-07 发布的 VM-VLA 预印本（KAIST、KIST）利用合成新视角、跨视角重建和粗粒度相机位姿条件，在推理时保持单 RGB 输入。论文 Table 1 的 LIBERO 四套件新视角平均成功率：多视角训练的 π0.5 为18.4%，VM-VLA 为77.3%（+58.9个百分点）；原视角分别76.6%和84.6%。Table 4 同一骨干逐项消融：仅多视角训练16.0%，加视角增广51.7%，再加重建71.2%，再加位姿条件77.3%。这些是作者报告的结果，不是精确手眼标定的独立收益；训练使用4张 H200，未核实总 GPU-hours。原始架构图见 [VM-VLA Figure 2](https://arxiv.org/html/2612.10381v1#S3.F2)，[项目主页](https://vmvla.github.io)。

启示：先量化相机外参错误与观测分布偏移，再决定使用几何补偿还是训练增强。二者不是互相替代的方案。

## 3. 理论起源与学术谱系

Roger Y. Tsai 与 Reimar K. Lenz 在1989年共同发表经典手眼标定论文（IBM 研究背景）；Frank C. Park 与 Bryan J. Martin 在1994年共同发表基于欧氏群的闭式求解方法（发表时署名 UC Irvine）。这两组是经 IEEE 原始文献核实的合作关系，而非推断的师承。现代方法将显式几何约束与可微渲染、学习式对应和主动采集结合。文献见末尾。

## 4. 从坐标链推导 AX=XB

设齐次变换 $T_{ab}$ 将 b 坐标系中的点变换到 a 坐标系。腕部相机固定于夹爪 g，基座为 b，相机为 c，静止标定板为 w。令 $G_i=T_{bg,i}$（编码器与 FK），$C_i=T_{cw,i}$（PnP），未知外参 $X=T_{gc}$，固定标定板位姿 $W=T_{bw}$。

$$W=G_iXC_i=G_jXC_j$$

左乘 $G_j^{-1}$、右乘 $C_i^{-1}$，定义相对运动：

$$A_{ij}=G_j^{-1}G_i,\qquad B_{ij}=C_jC_i^{-1}$$

$$\boxed{A_{ij}X=XB_{ij}}$$

展开刚体变换的旋转和平移：

$$R_AR_X=R_XR_B$$

$$(R_A-I)t_X=R_Xt_B-t_A$$

远离旋转对数的分支歧义时，令 $a_k=\log(R_{A_k})^\vee$，$b_k=\log(R_{B_k})^\vee$，由旋转共轭得到 $a_k=R_Xb_k$。构造 $M=\sum_k a_kb_k^\top=U\Sigma V^\top$，解正交 Procrustes 问题：

$$\hat R_X=U\operatorname{diag}(1,1,\det(UV^\top))V^\top$$

然后堆叠平移方程 $Ht_X=y$，其中 $H$ 的每个块为 $R_A-I$，$y$ 为 $\hat R_Xt_B-t_A$。最小二乘解为：

$$\hat t_X=H^\dagger y$$

一般需至少两个不平行的有效旋转轴，并检查噪声下奇异值，而非只看位姿数量。若所有旋转绕 z 轴，则 $(R_A-I)e_z=0$，所以沿 z 的外参平移不可辨识；采集更多同轴运动也不能消除该自由度。非线性精化可在 SE(3) 上最小化闭环残差，并按旋转和平移噪声协方差加权，不能直接把 rad 与 m 等权相加。

## 5. 时间偏移为什么会伪装成空间误差？

约定相机时间戳为 t，机器人应在 $t+\delta$ 读取位姿。对固定相机观察机器人上的三维点，简化预测 $p_c=T_{cb}p_b(q(t+\delta))$。小时间误差导致一阶位置误差：

$$\Delta p_c\approx R_{cb}J_p(q)\dot q\,\Delta\delta$$

如果末端匀速0.25 m/s、时间错位80 ms，误差约20 mm。相机旋转误差2度、点深度0.6 m时，垂直于视线的偏差约 $0.6\sin 2^\circ=20.94$ mm。这是独立教学算例，不是论文实测；两类误差不能简单相加为实际误差。

联合标定可最小化像素重投影残差：

$$\min_{X,W,\delta}\sum_{i,k}\rho\left(\|u_{ik}-\pi(KC_i^{\rm pred}P_k)\|^2\right)$$

其中 $C_i^{\rm pred}=X^{-1}G(t_i+\delta)^{-1}W$；$P_k$ 是板上角点，$K$ 是内参，$\pi$ 是透视除法（实际还需畸变模型）。静止时对时间偏移的导数近零；单一恒定运动也可能与固定外参相互补偿。应包含多轴、变速的可控运动，并使用留出轨迹验证。

| 工程变量 | 来源及形状 | 单位 |
|---|---|---|
| G, C, X, W | FK / PnP / 外参，4×4 | m、无量纲旋转 |
| q, dq | 编码器，n维 | rad、rad/s |
| K, u | 内参3×3、角点 N×2 | px |
| delta | 同步日志、曝光时刻 | s |
| H | 相对运动矩阵，3M×3 | 无量纲 |

## 6. 最小可复现实验（MVP）

CPU 即可。Python 3.10+，安装 numpy scipy opencv-python（OpenCV 4.x）。以下合成脚本保存为 audit.py，运行 python audit.py。输入20对 4×4 变换，前15对标定、后5对验证；无真实硬件及噪声。

~~~python
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

rng = np.random.default_rng(7)
def T(rot, pos):
    a = np.eye(4)
    a[:3,:3], a[:3,3] = rot, pos
    return a
X = T(R.from_euler('xyz',[20,-10,15],degrees=True).as_matrix(),
      [0.04, -0.02, 0.10])
W = T(np.eye(3), [0.45,0.1,0.3])
def trial(degenerate=False):
    rot = (R.from_euler('z', rng.uniform(-60,60,(20,1)),degrees=True)
           if degenerate else R.random(20,random_state=rng))
    G = np.array([T(r,p) for r,p in zip(rot.as_matrix(),
                  rng.uniform(-.2,.2,(20,3)))])
    C = np.array([np.linalg.inv(g@X)@W for g in G])
    A = np.concatenate([(np.linalg.inv(G[j])@G[0])[:3,:3]-np.eye(3)
                        for j in range(1,15)])
    print('rank:',np.linalg.matrix_rank(A,tol=1e-8))
    if np.linalg.matrix_rank(A,tol=1e-8)<3: return
    r,t = cv2.calibrateHandEye(G[:15,:3,:3],G[:15,:3,3],
            C[:15,:3,:3],C[:15,:3,3],method=cv2.CALIB_HAND_EYE_PARK)
    Xhat=T(r,t.ravel())
    P=G[15:]@Xhat@C[15:]
    et = 1000*np.linalg.norm(Xhat[:3,3]-X[:3,3])
    er = np.rad2deg(R.from_matrix(r.T@X[:3,:3]).magnitude())
    ep = 1000*np.sqrt(np.mean(np.sum(
        (P[:,:3,3]-W[:3,3])**2,axis=1)))
    print('translation error mm:',round(et,6))
    print('rotation error deg:',round(er,6))
    print('held-out target RMS mm:',round(ep,6))
trial();trial(True)
~~~

本期实际运行结果：多轴旋转的 H 秩为3，外参平移误差、旋转误差及留出板位置 RMS 均在输出精度内为0；同轴旋转的秩为2，程序拒绝求解。零误差只说明无噪声构造正确，并不代表真机精度。

迁移：使用 [OpenCV 官方接口](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) 和 [MoveIt 标定工具](https://github.com/moveit/moveit_calibration)，将 G 替换为真实 FK、C 替换为标定板 PnP 输出。建议20–30个安全、分散位姿，另留5–10个位姿；CPU 求解成本低，主要开销是采集和验证，实际墙时未测。避免把本代码生成的随机位姿发送给机器人。

闭环：离线标定 → 留出重投影及板位置一致性 → 将外参写入独立坐标变换层 → 观测到机器人坐标目标 → 仿真 / 无动作检查 → 经限位、碰撞与急停检查后低速验证 → 记录残差和失败。发现安装松动、异常残差或时钟漂移立即停用该外参。固定外部相机的眼在手外问题需重新定义坐标链，不可直接套用上述腕部输入。

## 7. 近期论文案例与收益成本

2026-11-30 的 [HECK](https://arxiv.org/abs/2611.41721) 使用深度、关节和机器人模型，通过候选变换渲染及跨配置验证做无标定板外参估计；作者摘要报告三个真实设置中位误差低于2 cm，AUC 较各设置最强 RGB 对照高8–29点；同一观测预算下25个相机位置中76%达到2 cm内，对照棋盘格40%（+36个百分点）。2026-11-02 的 [SyncHeC](https://arxiv.org/abs/2611.02999) 则同时估计空间与时间偏移；摘要报告7自由度机械臂6.5 s运动下平移误差2.1 mm、触碰误差3.4 mm、延迟误差2.7 ms；作者报告跨六类策略及六任务1800组配对的成功率改善8.1个百分点（95% CI 6.3–9.9）。两篇仅核实摘要，未获得全文实验表及原图，不能确认完整基线协议或计算成本；结果不可直接横向比较。

低成本替代：静止棋盘格采集先做空间标定，再用同步硬件触发或时间戳诊断。若策略不使用外参、任务不精细且相机固定，增加复杂标定模块未必划算。无标定板方案适合已有日志或标定板难以布置的场景，但需要准确机器人模型、足够可见几何与相应传感器。

## 8. 公平实验、验收与误区

| 组别 | 方法 | 隔离问题 |
|---|---|---|
| A | 原始外参及原时间戳 | 部署基线 |
| B | 重新空间标定 | 空间误差 |
| C | B + 时间同步 | 时间偏移 |
| D | C + 视角增强微调 | 视觉分布偏移 |

固定任务、初态、checkpoint（A–C）、控制频率及安全限制；D 报告新增数据、训练步数和 GPU-hours。先用留出位姿报告重投影 RMS、板位置散布、最小奇异值，再以配对仿真或受控真机报告成功率、末端误差、p95延迟与安全事件。建议开发阶段目标：留出位置 RMS ≤5 mm 且低于旧外参、无新增安全事件；精度要求应按任务公差调整，不能把5 mm当通用安全标准。若标定误差改善但任务成功率不升，检查遮挡、内参、坐标单位、相机分布偏移，再决定是否训练。常见误区：混淆 T_gc 与 T_cg；毫米与米混用；将接收时刻当曝光时刻；用相邻帧随机切分造成泄漏；用低像素误差冒充真实抓取精度。

## 9. 课后题与今天可以直接做什么

1. 0.4 m/s 的末端运动遇到50 ms时间错位，位置误差是多少？答：约20 mm。
2. 所有相对旋转只绕 z 轴，为什么多采样也无法求出 z 向平移？答：H 存在 e_z 零空间。
3. 换相机后几何误差已恢复，但纯视觉 VLA 仍失败，怎么办？答：先做原视角对照和遮挡诊断，再做等预算视角增强实验。

今日行动：运行 audit.py，检查自己的外参方向、时间戳定义及留出标定残差。无需先重新训练模型。第051–060讲周期完成，下一讲061。

## 10. 参考文献

- Tsai & Lenz, 1989, [IEEE](https://doi.org/10.1109/70.34770)。
- Park & Martin, 1994, [IEEE](https://doi.org/10.1109/70.326576)。
- VM-VLA, 2026-12-07, [原文](https://arxiv.org/html/2612.10381v1)。
- HECK, 2026-11-30, [摘要](https://arxiv.org/abs/2611.41721)。
- SyncHeC, 2026-11-02, [摘要](https://arxiv.org/abs/2611.02999)。
