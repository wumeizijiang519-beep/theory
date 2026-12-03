# 第007讲｜Flow Matching：为什么现代 VLA 越来越多地采用流匹配？

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

**日期：2026 年 10 月 20 日**  
**难度：★★★★☆｜预计阅读：4 分钟**  
**前置知识：** Diffusion Policy、概率分布、神经网络

### 一、背景与动机

上一讲介绍了 Diffusion Policy：通过多步去噪，从随机噪声生成机器人动作序列。

但多次去噪意味着较高的推理开销。对于需要实时控制的机器人，如何高效生成连续动作十分重要。

**Flow Matching（流匹配）提供了另一种思路：学习一个速度场，让随机噪声沿连续轨迹逐渐变成合理的动作。**

它是 π₀ 等 VLA 模型采用的重要生成技术。

### 二、核心原理

假设：

- $x_0$：随机高斯噪声。
- $x_1$：专家演示中的真实动作序列。
- $\tau\in[0,1]$：生成过程中的连续时间。

最简单的直线路径定义为：

$$
\boxed{x_\tau=(1-\tau)x_0+\tau x_1}
$$

对时间求导：

$$
\boxed{\frac{dx_\tau}{d\tau}=x_1-x_0}
$$

因此，可以训练神经网络预测从噪声走向目标动作的速度：

$$
\boxed{
\mathcal L_{\mathrm{FM}}
=
\mathbb E\left[
\|v_\theta(x_\tau,\tau,c)-(x_1-x_0)\|^2
\right]
}
$$

其中 $c$ 表示视觉、语言和机器人状态等条件信息。

这是一种基于线性条件路径的 Flow Matching 训练目标。更一般的 Flow Matching 可以使用其他概率路径。

### 三、推理时如何生成动作？

训练完成后，从随机噪声出发：

$$
x_0\sim\mathcal N(0,I)
$$

利用模型预测的速度场更新：

$$
x_{\tau+\Delta\tau}
=
x_\tau+\Delta\tau\,v_\theta(x_\tau,\tau,c)
$$

不断积分，最终获得机器人动作序列。

直观流程：

**随机噪声 → 预测运动方向 → 沿速度场积分 → 生成动作**

### 四、与 Diffusion Policy 的区别

| 比较 | Diffusion Policy（DDPM形式） | Flow Matching |
|---|---|---|
| 学习目标 | 噪声预测 | 速度场预测 |
| 生成过程 | 逐步去噪 | 连续流积分 |
| 数学基础 | 扩散概率模型 | 连续归一化流 |
| 推理特点 | 多步反向采样 | 可采用 ODE 数值求解 |

**注意：Flow Matching 不保证一定比 Diffusion 快。** 实际速度取决于网络规模、轨迹曲率、数值积分方法和步数。

此外，两者并非完全对立，Flow Matching 也可以使用与扩散模型相关的概率路径。

### 五、具身智能应用：π₀

Physical Intelligence 的 π₀ 将预训练视觉语言模型与基于 Flow Matching 的 Action Expert 结合。

模型接收：

$$
c=(\text{图像},\text{语言},\text{机器人状态})
$$

并生成连续机器人动作序列。

原始 π₀ 论文使用长度为 50 的动作块，在报告的实验配置中采用 10 步积分生成动作。

这使流匹配成为理解现代 VLA 连续动作生成机制的重要基础。

### 六、推荐阅读

**① Flow Matching for Generative Modeling**  
Lipman et al., ICLR 2023

[阅读论文](<https://arxiv.org/abs/2210.02747>)

**② π₀: A Vision-Language-Action Flow Model for General Robot Control**  
Black et al., RSS 2025

[阅读论文](<https://arxiv.org/abs/2410.24164>)

### 七、一句话总结

> **Flow Matching 将动作生成转化为速度场学习：模型不直接预测最终动作，而是学习如何把随机噪声连续地变换成符合观测条件的机器人动作。**
