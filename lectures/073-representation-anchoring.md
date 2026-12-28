# 第073讲｜表征锚定与灾难性遗忘：VLA 后训练如何保住语义能力

2026-12-29 · 难度：4/5 · 前置：第005讲 BC、第014讲 KL、第053讲多任务梯度冲突。本文讨论固定旧模型的函数空间约束，而非梯度手术或记忆状态更新。

## 1. 实际瓶颈与选型

机器人只在绿色杯子上训练，测试指令改成粉色杯子时，仍抓绿色杯子。即使训练集动作误差很低，VLM 原有的语义辨别能力也可能在动作微调中丢失。增加同分布示教未必解决这个问题。

如果目标是少量示教适配新技能、同时保留对新物体和语言的泛化，先比较冻结 backbone、低学习率 LoRA 和表征锚定（Representation Anchoring）。锚定只在训练阶段增加教师前向及损失，不必在机器人推理时加载教师。若任务固定且冻结特征已足够，不值得增加模块。

## 2. 热点事件 → 理论机制 → 科研启示

2026-12-23，Anchor-Align 论文 v4 修订（首版 2026-07-15），增加对单臂和双臂任务的评估论述。原始出处：[arXiv v4](https://arxiv.org/html/2607.13429v4)。作者通过冻结教师约束中间特征，并从示教动作构造方向语言监督。它提示我们：语义保留和动作可解码性是两个不同目标，应分别测量，而非仅看 BC loss。该文为预印本；实验是作者报告，并非独立复验。本讲不推断修订日期等于首次发布日期。

## 3. 理论起源与人物谱系

2017 年 Kirkpatrick 等提出 Elastic Weight Consolidation (EWC)，借助参数重要性减缓旧任务遗忘。James Kirkpatrick 与 Razvan Pascanu 共同署名并参与研究设计（[PNAS 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/)）。2026 年 Dwip Dalal、Svetlana Lazebnik（UIUC）、Unnat Jain（UC Irvine）共同署名 Anchor-Align，后两人为论文标注的共同指导者（[作者项目页](https://anchoralignvla.github.io/)）。这五位人物的关系为公开署名/指导声明，不推断学位导师或两组间直接师承。

理论路线：持续学习的参数重要性 → 冻结教师特征蒸馏 → VLA 同观测语义与动作联合监督。EWC 是相关先例，并非 Anchor-Align 直接使用的算法。

## 4. 数学推导：从参数约束到函数约束

设观测 $x=(I_t,l,q_t)$，其中图像、语言指令、关节状态共同构成策略输入。预训练参数为 $\theta_0$，微调参数为 $\theta$，动作头参数为 $\phi$。监督动作块 $A\in\mathbb R^{B\times K\times d_a}$。以回归头为教学例子：

$$L_{\rm BC}=\mathbb E\|g_\phi(h_\theta(x))-A\|^2.$$

普通参数正则为 $\|\theta-\theta_0\|^2$，但参数变化与语义功能变化并非等价。定义固定教师的隐藏特征 $h^0=h_{\theta_0}(x)$，在相同视觉/语言 token 上匹配各层：

$$L_{\rm anc}=\frac1{L}\sum_{j=1}^L\frac{\|M\odot(H^j_\theta-H^j_0)\|_F^2}{d\sum M}.$$

$M$ 为有效 token 掩码（沿特征维广播）；$d$ 为隐藏宽度，$L$ 为匹配层数。教师禁止反传。对 $\Delta=\theta-\theta_0$ 一阶展开（以下将所有有效特征展平，吸收归一化常数）：

$$h_\theta(x)-h^0(x)\approx J_x\Delta,\qquad J_x=\left.\frac{\partial h}{\partial\theta}\right|_{\theta_0}.$$

$$L_{\rm anc}\approx\Delta^T G\Delta,\qquad G=\mathbb E_x[J_x^TJ_x]\succeq0.$$

因为任意向量 $z$ 有 $z^TGz=\mathbb E\|J_xz\|^2\ge0$，所以 $G$ 是半正定的局部功能度量。它不是一般意义的 Fisher 信息矩阵；EWC 采用基于旧任务概率模型的 Fisher 对角近似。若特征采用固定方差高斯观测模型，两者才有特定联系。

在固定动作头的局部二次近似下，令 BC 梯度为 $g$、半正定曲率为 $H$，目标为

$$\min_\Delta\ g^T\Delta+\tfrac12\Delta^TH\Delta+\tfrac\lambda2\Delta^TG\Delta.$$

求导：$g+(H+\lambda G)\Delta=0$。若矩阵正定，解为

$$\boxed{\Delta^*=-(H+\lambda G)^{-1}g.}$$

若奇异可加小阻尼或选最小范数解。高敏感方向受到更强抑制；零空间仍可学习。实际深网无需构造矩阵，直接反传特征损失即可。该推导只在局部有效，且采样分布未覆盖的旧能力没有保证。

方向监督：把每步平移增量 $a_{k,1:3}$ 转换到统一基座坐标，计算 $\bar a=K^{-1}\sum_k a_{k,1:3}$。当 $\|\bar a\|_2\ge\tau$ 时，令 $j^*=\arg\max_j|\bar a_j|$，依据其符号映射为六个方向之一。预测方向概率 $p=\operatorname{softmax}(Wh_{\rm pre})$，联合目标：

$$L=L_{\rm BC}+\lambda_aL_{\rm anc}-\lambda_d\mathbb E_{\rm valid}\log p_y.$$

教学式使用六类头；Anchor-Align 原方法为可训练投影加冻结词表语言头。方向标签不是额外部署指令，不可把旋转、夹爪开合也粗暴映射为平移方向。

## 5. 数值算例：保留哪些方向？

考虑二维归一化特征，旧权重 $w_0=(1,0)$。训练输入两维完全相关，$x=(s,s)$，目标 $2s$；OOD 时第二维变成 $-s$，但目标仍为 $2s$，$s\in\{-1,1\}$。从相同旧权重出发，比较冻结、无正则 BC（最小更新范数）、普通 L2 和功能锚定。锚定参考数据协方差为 $G=\operatorname{diag}(1,4)$，即第二维对旧功能更敏感。所有数值均为合成教学算例。

对 BC 加锚定，令 $r=2-w_1-w_2$，损失为 $\frac12r^2+\frac12[(w_1-1)^2+4w_2^2]$。一阶条件给出 $w_1=1+r,w_2=r/4$，代入得 $r=4/9$，所以 $w=(13/9,1/9)$。OOD 输出为 $4s/3$。

| 方法 | 权重 | ID RMSE | OOD RMSE |
|---|---|---:|---:|
| 冻结 | (1,0) | 1.000 | 1.000 |
| BC | (1.5,0.5) | 0.000 | 1.000 |
| L2 | (4/3,1/3) | 0.333 | 1.000 |
| 功能锚定 | (13/9,1/9) | 0.444 | 0.667 |

锚定在这个特定构造中以 ID 精度换取 OOD 误差降低 33.3%。若参考协方差错误，收益可能反转；这些数值不是机器人成功率。

## 6. 工程变量与控制闭环

| 变量 | 单位/形状 | 来源 |
|---|---|---|
| I | B×T×C×H×W；像素 | RGB 相机时间戳 |
| q | B×n；rad 或 m | 编码器 |
| A | B×K×7 | 示教末端增量及夹爪 |
| H | B×N×d | Transformer hidden states |
| M | B×N；布尔 | attention mask 与 token 类型 |
| tau | m/步或归一化量 | 依动作定义设定 |

训练：同步相机和状态 → 同一输入分别进入固定教师与学生 → BC + 锚定 + 方向监督 → 仅更新学生与动作头。部署：相机/编码器 → 学生 VLA → 动作块 → 执行层限幅和独立安全监控 → 新观测 → 重规划。教师及辅助语言头不参加控制；控制频率取决于部署系统，而不是训练损失。

## 7. 近期论文与公平 baseline

Anchor-Align v4 的 Table 3（仿真，VLA-Adapter 对照）：

| 方法 | LIBERO-PRO | LIBERO-Plus |
|---|---:|---:|
| BC | 61.0% | 85.1% |
| 仅方向对齐 | 65.9% | 88.6% |
| 仅锚定 | 68.1% | 87.3% |
| 完整方法 | 71.9% | 90.3% |

完整方法分别提高 10.9 和 5.2 个百分点。作者在 xArm7 的 StarVLA 对照中报告线缆插入 10%→50%（每条件每方法 20 次）；这对应 2/20→10/20，样本有限，不能视为通用真机收益。[作者原始方法图 Figure 2](https://arxiv.org/html/2607.13429v4/figure2.png)（直接图像本次未能取得；原文图注可读）。

近月独立案例：2026-12-14 ActAlign，通过动作嵌入重建及共享动作解码器改善动作相关表征，而非固定教师蒸馏。LIBERO 训练、LIBERO-Plus OOD 评估中，QwenGR00T 对照平均 74.1%，ActAlign 78.4%（+4.3 pp）；初始机器人状态变化 55.5%→60.2%。不同论文协议不可直接排名。[原文 Table 1 与 Figure 4](https://arxiv.org/html/2612.21677v1)；[公开代码入口](https://github.com/Lydia-yang/ActAlign)。

## 8. 实践收益与成本

Anchor-Align Table 5 报告相同硬件下 BC 每迭代 1.28 s，完整方法 1.64 s（约 +28%），额外显存 0.7 GB；对照 Co-training + KI 为 2.50 s、额外 5 GB。若 10,000 步、单卡且每步耗时稳定，算术外推为 3.56→4.56 GPU-hours；实际多卡总成本需要乘卡数并计入其他开销。这不是论文实测总训练成本。教师仅训练使用，因此理论上不增加部署网络前向次数，但未实测 p50/p95、控制频率或真机墙时。

优先比较冻结、低 LR 和 LoRA；若 IID/OOD 表现均好，或锚定限制必要的视觉适配，应停止增加复杂度。不能用特征距离下降证明旧语义能力必然保留。

## 9. MVP：当天可做的离线实验

环境 Python 3.10+、NumPy（https://numpy.org/），CPU；输入 X 为 2×2，Y 为 2，旧权重 2，输出 ID/OOD RMSE。下面代码可直接运行，使用解析式求解，避免优化器差异。教学实验不使用真实机器人数据。

```python
import numpy as np
X = np.array([[1., 1.], [-1., -1.]])
Z = X * [1., -1.]
y = 2 * X[:, 0]
w0 = np.array([1., 0.])
H = X.T @ X / len(X)
g = X.T @ (y - X @ w0) / len(X)
models = {'frozen': w0, 'BC': w0 + np.linalg.pinv(H) @ g}
for name, G in [('L2', np.eye(2)), ('anchor', np.diag([1., 4.]))]:
    models[name] = w0 + np.linalg.solve(H + G, g)
for name, w in models.items():
    rmse = lambda A: np.sqrt(np.mean((A @ w - y)**2))
    print(name, w, rmse(X), rmse(Z))
```

命令：`python -m pip install numpy`，保存代码为 `mvp.py` 后 `python mvp.py`。验收：BC ID 误差接近 0，anchor OOD RMSE 接近 2/3，误差偏离 1e-6 则先检查公式及归一化。改变 G 的对角元素和锚定权重，观察收益反转条件。

第二阶段：使用 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 与 [Anchor-Align 项目页](https://anchoralignvla.github.io/) 的公开入口。选一个任务、同一 checkpoint、固定示教/训练步数与评估初始状态；比较 BC、冻结、LoRA、仅锚定、仅方向、完整方案，另外比较随机打乱方向标签。建议起步 B=8、K=8（依模型接口调整），锚定权重 0.05、方向权重 0.02（参考论文，不是通用最优值），先取 100 步检查显存及 loss，预算按实测 step time × 步数 × GPU 数估计，不承诺固定显存。

在训练 loop 中获取学生与 no_grad 教师同层 hidden states，屏蔽 padding 和动作 token，新增归一化 MSE；方向辅助 CE 只对有效样本计算，无有效样本则置零。伪代码：teacher.eval(); teacher.requires_grad_(False); forward_same_inputs(); loss_bc + weighted_losses; backward_student(); step()。评估按种子和任务配对，至少 3 个种子，报告 ID/OOD 成功率、GQA 或独立语义探针准确率、动作误差、训练开销及推理 p50/p95。数据按整条 episode 分割，禁止相邻帧泄漏。初始验收目标为 OOD +5 pp 且 ID 下降不超过 2 pp（建议阈值，非已验证结果）。若没有收益或超出显存/墙时预算，停用模块。排查：token 对齐 → 教师冻结 → 单位/坐标 → mask → loss 梯度尺度 → 评估数据泄漏。真机仅在受控条件、独立限位/碰撞监控与急停下验证。

## 10. 常见误区、课后题与行动

误区：冻结教师不等于冻结学生；训练方向一致不等于闭环动作正确；特征 MSE 受尺度和基底影响；训练时锚定的分布之外无严格保证。若教师和学生不同架构，需先解决特征维数及语义对齐。

课后题：(1) 当 G=I 时，上述局部解为何退化为普通参数 L2？(2) 为什么更大的 λ 不总是更好？(3) 将算例 G 改为 diag(4,1)，推导 OOD 误差。提示答案：(1) 等方度量；(2) 限制新技能；(3) r=4/9，w=(10/9,4/9)，OOD 输出 2s/3，RMSE=4/3。

今天可以直接做什么：先跑二维代码，再在一个公开 VLA checkpoint 的离线验证集上记录微调前后语义探针准确率和分层特征漂移；只有发现实际退化才加入锚定。

## 11. 参考文献与进度

- Kirkpatrick et al., 2017, Overcoming catastrophic forgetting in neural networks, PNAS. https://doi.org/10.1073/pnas.1611835114
- Dalal et al., 2026, Generalizable VLA Finetuning via Representation Anchoring and Language-Action Alignment, v4. https://arxiv.org/abs/2607.13429v4
- Yang et al., 2026, ActAlign. https://arxiv.org/abs/2612.21677

课程进度：073/080（本组 3/10），下一讲 074。已检查仓库历史主题索引，未逐篇重读前72讲。所有教学数据为公开合成示例；作者原图未嵌入，本讲使用原文图链接。二维 NumPy 代码已运行，结果与表一致；真实 VLA 实验未执行。
