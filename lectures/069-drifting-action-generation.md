# 第069讲｜Drifting Models：一步生成与多模态动作分布

2026-12-22 · WAM / VLA / 生成模型 · 难度：4/5 · 前置：概率密度、条件期望、Flow Matching（007）、动作似然（062）。

## 1. 实际瓶颈

同一观测下绕障碍物向左或向右均可成功，但直接回归平均动作可能撞向障碍物。多步扩散或流模型可以表达多模态，却需要反复前向。一步生成的目标是把分布匹配搬到训练时，部署时只执行一次动作头。它值得用于推理占据显著墙时、动作存在多解的任务；若动作近似确定，优先用简单 MSE 或小型高斯头。与第007讲不同，本讲研究训练期分布漂移而非推理期 ODE 积分。

## 2. 热点事件 → 理论机制 → 科研启示

Meta/KAIST 于2026-12-18公开 Drift-WAM [1]。视频分支用 Future Video Alignment（FVA）监督单次前向特征；动作分支用分量级漂移损失直接训练一步生成器，另保留流匹配辅助项。不是把已训练的十步模型简单改成一步，也不是无需预训练。代码发布状态：作者项目页尚未提供可运行代码。作者原始架构图：[Figure 3 对应项目图](https://63days.github.io/drift-wam/static/images/method.webp)（本期未取得图像文件，保留链接）。

同期新热点 AuroRUA [3] 于12月18日提交、12月21日进入论文列表，作者报告 LIBERO-PRO 成功率80.9%，采用从失败根源重启并反思指导的自训练。它与低层一步动作生成解决的是不同层级的瓶颈。Ora 官方仓库[4]本期仍显示技术报告待发布；不重复旧发布。π1 和 Skydive 已在065讲讨论。本期不将任何演示当成独立复现或通用能力证明。

## 3. 理论起源与学术谱系

Deng Mingyang、He Li、Kaiming He 为2026年 Generative Modeling via Drifting [2] 的共同作者；Juil Koo 与 Minhyuk Sung 为 Drift-WAM [1] 共同作者，前者在 Meta 实习期间完成工作，同时署名 KAIST。两组通过论文引用形成方法传承；以上为公开署名与实习关系，不额外推断导师关系。

## 4. 数学推导：训练时运输概率分布

设条件 $c$ 为观测与指令，动作块 $A\in\mathbb R^{H\times D}$，噪声 $z\sim\mathcal N(0,I)$。生成器 $f_\theta(z,c)$ 的推前分布为 $q_\theta=(f_\theta)_\#p_z$，目标是示教条件分布 $p(A|c)$。普通平方误差满足

$$\mathbb E\|a-Y\|^2=\|a-\mathbb E Y\|^2+\mathbb E\|Y-\mathbb E Y\|^2.$$

故其最优确定性输出是条件均值。若目标各以一半概率取 -1 和 +1，则均值为0，不属于任一目标模式。

为简化教学，使用高斯核 $k_h(x,y)=\exp(-\|x-y\|^2/(2h^2))$，定义归一化局部均值

$$m_r(x)=\frac{\int k_h(x,y)y\,r(dy)}{\int k_h(x,y)\,r(dy)}.$$

吸引项为 $m_p(x)-x$，排斥项为 $m_q(x)-x$，二者相减：

$$V_{p,q}(x)=m_p(x)-m_q(x).$$

当 $p=q$ 时两项相消，$V=0$。这是平衡的充分条件，不能反推有限样本或任意网络已匹配目标。高斯核下，令 $r_h(x)=\int k_h(x,y)r(dy)$，对 $x$ 求导得到

$$\nabla_x\log r_h(x)=\frac{m_r(x)-x}{h^2},$$

$$V_{p,q}(x)=h^2[\nabla\log p_h(x)-\nabla\log q_h(x)].$$

这解释了漂移方向与平滑后密度得分之差的联系。该教学核与原论文采用的距离核、双向归一化、自样本屏蔽和多温度场不同。

固定点回归目标：令 $x_g=f_\theta(z_g,c)$，停止梯度算子记作 $\operatorname{sg}$，则

$$\mathcal L=\frac1G\sum_g\|x_g-\operatorname{sg}(x_g+\gamma V_{p,q}(x_g))\|^2.$$

对生成样本的直接梯度为 $-2\gamma V/G$；停止梯度使优化器拟合移动后的目标而非对目标本身反传。推理无需再算漂移场。原 Drift-WAM 保留速度参数化，单次 Euler 更新为 $\tilde A=z-u_\theta(z,1;c)$；训练期间还保留辅助 Flow Matching 项。

## 5. 分量级漂移的收益与反例

每个样本为 H×D，单独对各分量完整 H 步轨迹计算场，能减少夹爪与关节等不同尺度的相互干扰。但边缘分布正确不等于联合分布正确。假设双臂合法动作只有 (-1,-1)、(+1,+1)，各50%；若生成器独立采样左右臂，两侧边缘完全匹配，合法联合动作却仅50%。因此还需比较跨臂同步、联合协方差、碰撞和真实任务结果。不能把分量级目标理解为要求独立采样。

## 6. 工程接口与闭环

| 变量 | 接口与形状 | 单位 |
|---|---|---|
| c | RGB-D、指令、本体状态 | 图像像素、关节 rad |
| A | action chunk，B×H×D | rad、m 或增量，按接口定义 |
| z | 生成噪声，B×G×H×D | 无量纲 |
| h、gamma | 核带宽、漂移尺度 | 标准化动作空间 |
| t_obs、t_act | 观测与执行时间戳 | s |

训练：观测编码 → 多个噪声样本 → 动作头 → 计算吸引/排斥 → 停梯度目标 → 优化。部署：采集新观测 → 单次视频特征前向 → 单次动作头 → 反归一化 → 独立限位、速度/碰撞检查 → 执行短前缀 → 更新观测。FVA 教师只在训练读未来，部署禁止未来信息泄漏。

## 7. 最小可复现实验（MVP）

Python 3.10+、NumPy；CPU，无需 GPU。下面是粒子运输审计，不是神经网络训练或论文复现。128个目标与生成粒子，一维标准化动作，200次迭代，带宽0.4、更新尺度0.15、随机种子7。

```python
import numpy as np
rng = np.random.default_rng(7)
p = np.r_[rng.normal(-1,.08,64), rng.normal(1,.08,64)]
x0 = rng.normal(0,.45,128)

def mean(x, y, h=.4):
    logw = -(x[:,None]-y[None,:])**2/(2*h*h)
    w = np.exp(logw-logw.max(1,keepdims=True))
    return (w@y)/w.sum(1)

def move(x, steps=200):
    x=x.copy()
    for _ in range(steps):
        x += .15*(mean(x,p)-mean(x,x))
    return x

def report(name,x):
    valid=np.mean(np.abs(np.abs(x)-1)<.2)
    print(name, round(valid*100,2), round(np.mean(x<0)*100,2),
          round(np.sqrt(np.mean((np.sort(x)-np.sort(p))**2)),4))

report('MSE',np.full_like(x0,p.mean()))
report('initial',x0)
report('drift',move(x0))
report('collapsed',move(np.zeros_like(x0)))
print('equilibrium max error',np.max(np.abs(mean(p,p)-mean(p,p))))
```

实际 CPU 结果（模式命中：距任一中心小于0.2；W2 为相同样本数的一维经验 Wasserstein-2）：

| 方法 | 模式命中 | 左模式占比 | W2 |
|---|---:|---:|---:|
| 确定性 MSE | 0% | 100% | 1.0059 |
| 初始粒子 | 3.91% | 59.38% | 0.6890 |
| 漂移后 | 98.44% | 55.47% | 0.4060 |
| 完全相同初始化 | 100% | 0% | 1.4209 |

最后一组说明完全坍缩的粒子在对称更新下无法自行分离，命中率高也不代表分布匹配。目标样本与自身计算的平衡场最大误差为0（仅代数自检）。矩阵复杂度 O(G²)，这里只需约128²个核元素；不是实际部署成本。

迁移入口：RoboTwin [5] 或 robomimic [6]。先冻结观测编码器，在20–50条公开示教上训练小型动作头；输入 B×H×D，建议 H=8、G=8、batch=32、学习率3e-4，按训练集标准化，带宽0.2/0.4/0.8验证，最多5000个动作窗口起步。估计单GPU或CPU冒烟即可，真实训练耗时未测。修改 action_head、loss、sampler、logger。验收：验证集模式覆盖和联合动作有效率同时提升，再做配对仿真；若模式坍缩、动作越限或延迟收益不成立则停止升级。排查顺序：归一化、噪声是否独立、stop-gradient、核温度、样本分组、联合一致性。该迁移实验尚未运行。

## 8. 实践收益与成本：论文证据

RoboTwin 2.0，50任务，作者报告[1]：

| 方法 | 成功率 | 每32步动作块平均延迟 |
|---|---:|---:|
| Faster-WAM 10步动作 | 93.1% | 175.9 ms |
| Faster-WAM 1步动作 | 68.9% | 45.5 ms |
| Faster-WAM-CD 1步 | 90.8% | 45.5 ms |
| Drift-WAM 1步 | 92.6% | 45.5 ms |

在单 H100 NVL、BF16、batch 1，30次预热后均值50次调用（含当前帧VAE，不含文本编码），延迟下降74.1%，相对十步基线成功率下降0.5个百分点。FVA+MSE 为88.3%，FVA+Drift 为92.6%；分量级场对比全块场90.8%→92.6%。真机四任务均值：十步 Faster-WAM 84%→91%，成功轨迹均时31.0→24.7秒（仅成功者，不是所有任务墙时）。训练 RoboTwin 用32张H200、29355步、全局batch1024；单节点8卡吞吐测量9.6→9.3样本/s，不能据此精确推算全量GPU-hours。端到端p95未报告或未核实。作者明确指出反应式策略缺乏高层规划与恢复能力。所有数字为作者报告，未独立复现；不能将45.5 ms等同22 Hz感知闭环，更不能等同机器人伺服频率。

## 9. 公平实验与常见误区

A：单步 MSE；B：多步 FM；C：同架构单步 FM；D：单步漂移；E：D+FVA。保持同数据、观测、动作尺度、执行长度、初始条件与种子，额外报告训练GPU-hours及总前向次数。建议3训练种子、每条件50配对初态冒烟，正式报告置信区间。指标：任务成功率、模式覆盖、联合有效率、端到端p50/p95、墙时（含失败）、安全干预率。固定条件的正样本若不足，不能跨不相容任务盲目混合。粒子结果不证明真实成功率；一步采样不保证精确似然；控制频率不等于采样频率。低成本替代方案是确定性回归或小型混合密度头，若已达标无需增加漂移训练。

## 10. 课后题

1. 两个等概率动作 -1 和 +1 的 MSE 最优输出是什么？答：0。
2. p=q 时漂移场为何为0？答：两个核局部均值完全相等；反向推论不自动成立。
3. 左右臂边缘分布正确是否足够？答：否，必须验证联合约束。

## 11. 今天可以直接做什么

运行上述 CPU 脚本，先用公开示教数据画出相同条件下动作的分布与模式。仅当平均动作确实破坏有效模式，且多步生成成本显著时，再训练一步生成头。学习进度：061–070周期9/10，下一讲070，届时需核查连续十讲原文并尝试合订。

## 12. 参考文献

[1] Koo et al., Drift-WAM, 2026-12-18, https://arxiv.org/html/2612.29867v1 ，https://63days.github.io/drift-wam/ （Table 1, 4, 5; §5.3; Appendix A/B）。

[2] Deng et al., Generative Modeling via Drifting, 2026-02-04, https://arxiv.org/abs/2602.04770 ，https://lambertae.github.io/projects/drifting/ 。

[3] Li et al., AuroRUA, 2026-12-18, https://arxiv.org/abs/2612.31345 。

[4] Ora 官方仓库：https://github.com/amazon-far/Ora （核查2026-12-22）。

[5] RoboTwin：https://github.com/RoboTwin-Platform/RoboTwin 。

[6] robomimic：https://github.com/ARISE-Initiative/robomimic 。
