# 第051讲｜混合力位控制：在约束方向控力，在自由方向控位

2026-12-03 · 机器人控制 × 接触操作 × VLA  
难度：★★★★☆；前置：Jacobian（003）、阻抗/导纳（004）、接触力学（025）。

## 1. 热点事件 → 理论机制 → 科研启示

2026-11-22，Keerthi Vasan Murugan、Fangguo Zhao、Jiafei Duan（NUS、浙江大学合作）发布 Force2Act 预印本。近7天检索未找到更适合本讲的可核实新案例，因此将窗口扩展至30天。该方法让全局策略每个 action chunk 输出相对力与位姿，并以 Mixture of Force Experts 在每个控制步调节接触力。启示：感知力不等于控制力；学习策略可以产生任务级参考，快速控制器负责接触方向上的反馈。这是作者实验所支持的研究路线，而非通用安全保证。

原文：[Force2Act](https://arxiv.org/html/2611.29208v1)；[作者项目与原始图1、图5入口](https://magiclab-nus.github.io/Force2Act/)。

## 2. 理论起源与学术谱系

1980年，Marc H. Raibert 与 John J. Craig 在 JPL/Caltech 合作提出混合力位控制，1981年发表于 ASME JDSMC。2026年，Murugan、Zhao、Duan 合作将学习式全局规划与反应式力调节结合。五位人物的关系仅据公开共同作者及机构信息确认，不推断导师关系。

第004讲关注阻抗/导纳如何塑造力与运动之间的关系；本讲关注如何通过任务坐标系投影分配控制目标。两者互补，而非同义。

## 3. 数学推导：把任务空间分成两个子空间

考虑三维平移，令单位接触法向为 $n\in\mathbb R^3$，定义力控制投影和位置控制投影：

$$
P_f=nn^\top,\qquad P_p=I-nn^\top.
$$

由 $n^\top n=1$ 可知：

$$
P_f^2=P_f,\quad P_p^2=P_p,\quad P_fP_p=0.
$$

擦桌面时沿法向调节压力，沿切平面追踪擦拭轨迹。令 $p_d,p$ 为期望与实际位置，$v_d,v$ 为速度，$f_n=n^\top f$ 为测得的压缩接触力（约定正号表示压紧），$f_d$ 为目标法向力。定义一个简化的速度型导纳混合控制器：

$$
v_c=P_p[v_d+K_p(p_d-p)] + n k_f(f_d-f_n).
$$

其中 $n$ 指向压入表面的方向；传感器实际报告的反作用力应先做符号变换。$K_p$ 单位为 $\mathrm{s^{-1}}$，$k_f$ 单位为 $\mathrm{m/(N\,s)}$。第一项不能产生法向速度，第二项不能产生切向速度。此式是教学控制器，不是 Force2Act 的原始控制律。

通过 Jacobian 映射到关节速度：

$$
\dot q_c=J^\top(JJ^\top+\lambda^2 I)^{-1}v_c.
$$

这里 $J$ 仅指平移 Jacobian，$\lambda$ 为阻尼项；需另行处理姿态、关节限位及冗余自由度。力矩型控制器则可采用 $\tau=J^\top w$ 加动力学补偿。不可将速度与力直接相加。

## 4. 局部稳定性：为什么力环增益不能无限增大？

设接触环境局部为线性弹簧，压入量 $\delta$（m），刚度 $k_e$（N/m），$f_n=k_e\delta$。固定目标力，理想速度跟踪给出：

$$
\dot\delta=k_f(f_d-k_e\delta).
$$

令误差 $e=f_d-f_n$，得

$$
\dot e=-k_e k_f e,\qquad e(t)=e(0)e^{-k_e k_f t}.
$$

以周期 $T_s$ 进行理想前向欧拉离散：

$$
e_{j+1}=(1-T_s k_e k_f)e_j.
$$

故渐近稳定要求 $0<T_s k_e k_f<2$；若希望无振荡单调收敛，则取 $0<T_s k_e k_f\le1$。这只适用于持续接触、无额外延迟、线性刚度和理想速度跟踪；真实传感器滤波、延迟、饱和及接触切换均会改变稳定域。

## 5. 数值算例与工程接口

设 $f_d=8$ N，初始力2 N，$k_e=1000$ N/m，$k_f=0.002$ m/(N s)，控制周期 $T_s=0.01$ s。初始误差6 N，法向速度12 mm/s，误差每步乘0.98。50步后力约为 $8-6(0.98)^{50}=5.815$ N；稳态压入量8 mm。若刚度升至100000 N/m，乘子变为-1，理想模型也不再渐近收敛。实际部署必须设置速度、力、加速度与接触丢失保护；数值只作教学，不作为设备参数。

| 变量 | 工程获取或接口 | 单位 |
|---|---|---|
| $p,v$ | 正运动学、编码器速度 | m, m/s |
| $f_n$ | 腕部六维力传感器或力估计，去零偏与重力 | N |
| $n$ | 表面几何或接触状态估计 | 无量纲 |
| $k_e$ | 接触辨识或刚度范围 | N/m |
| $T_s$ | 实际控制循环周期 | s |

控制闭环（教学自绘逻辑）：VLA 低频生成位姿/力参考 → 接触状态估计与坐标变换 → 高频混合力位控制 → 关节执行 → F/T 和编码器反馈 → 安全监控及必要时重新规划。自由空间使用受限位置控制；接触确认后平滑进入力环；接触丢失时不得无限追力。

## 6. 算法伪代码

~~~python
# Teaching pseudocode, not hardware-ready
while running:
    p, v, wrench = observe_synced()
    if new_chunk_needed():
        ref = policy(observation)
    n, contact = estimate_contact()
    if unsafe(wrench, p) or stale_observation():
        safe_stop()
        break
    if contact:
        Pf = outer(n, n)
        Pp = eye(3) - Pf
        fn = calibrated_compressive_force(wrench, n)
        vc = Pp @ (ref.v + Kp @ (ref.p-p))
        vc += n * kf * (ref.force - fn)
    else:
        vc = bounded_free_space_motion(ref, p)
    qdot = damped_ik(J, limit_velocity(vc))
    send_checked_joint_command(qdot)
~~~

## 7. 近期论文案例：Force2Act 的实验证据

论文 Table 2 使用同一示教数据及固定种子，五项仿真任务共305次试验；各方法使用其原设计底层控制器，整体成功率按试验数加权。ACP 从力反馈预测柔顺控制器刚度；ForceVLA 将力输入融合进 pi0；Force2Act 增加相对力规划和每步反应式力专家。

| 指标 | Baseline | Force2Act | 差值 |
|---|---:|---:|---:|
| 仿真总体（ACP） | 77.0% | 93.8% | +16.8 pp |
| 仿真 USB 插入（ACP） | 96.0% | 76.0% | -20.0 pp |
| 真机总体（ManiFlow） | 27.5% | 94.2% | +66.7 pp |
| 重块翻转（ACP，0.418 kg） | 3/20 | 20/20 | +17次 |

真机使用 Flexiv Enlight L，四个任务六种条件，每条件20次，共120次/方法。示教块质量0.116 kg；重块和10度斜坡为变化条件。论文还报告反应式调节使翻转失败从30/150降至10/150。USB 负面结果说明，力控制不能取代精确横向对准。总体提升不能单独归因于投影或任一专家；不同架构和控制器的比较不是单因素消融。论文为预印本，数值为作者报告。

## 8. 可复现实验与科研问题

研究问题：学习接触方向能否比人工指定法向更好地泛化到未知倾角？固定策略 checkpoint、演示、传感器、控制周期、随机初始状态、最大墙时。A：位置控制；B：固定法向混合控制；C：B+在线法向估计；D：C+快速力参考修正。C 与 B 只改变法向估计，D 与 C 只改变参考修正。分层测试倾角、刚度、摩擦，分别报告任务成功率、法向力 RMSE（N）、峰值力（N）、切向误差（mm）、接触丢失率与墙时。校准与测试分离；不要因测试结果反调阈值。

## 9. 常见误区与课后题

误区：六维力和位姿不能未经量纲转换直接混加；法向估计偏差会导致切向运动产生额外压力；快速反馈并不自动保证稳定。课后题：若 $T_s=0.01$ s、$k_e=20000$ N/m，理想离散渐近稳定的 $k_f$ 上界是什么？答：$0.01$ m/(N s)，严格小于该值。若法向旋转，应同步更新两个投影，不能只改变力方向。

## 10. 参考文献与学习进度

- Raibert & Craig, Hybrid Position/Force Control of Manipulators, 1981. https://doi.org/10.1115/1.3139652 （早期记录：https://ntrs.nasa.gov/citations/19810036682）
- Murugan, Zhao & Duan, Force2Act, 2026-11-22, Table 2、Table 6、Figure 1、Figure 5. https://arxiv.org/html/2611.29208v1
- 作者原图、代码入口：https://magiclab-nus.github.io/Force2Act/

第051讲完成，051–060学习周期 1/10。已检查仓库可见讲次；031–046及047的缺失正文使历史去重不能得到完全保证。核心收获：混合力位控制的关键不是同时控制所有方向的力和位置，而是在互补的任务子空间中分配目标，并保证快速反馈的稳定性。
