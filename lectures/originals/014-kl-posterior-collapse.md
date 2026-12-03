# 第014讲｜KL Divergence 与 Posterior Collapse：为什么世界模型可能学出无效的潜变量？

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

(世界模型 × 表征学习) 2026 年 10 月 27 日 · 难度 ★★★★☆ · 约 3 分钟

### 一、背景与动机

上一讲介绍了 RSSM：使用历史记忆与随机潜变量预测环境状态。

但存在一个隐患：模型虽然训练损失不断下降，潜变量 $z_t$ 却可能不再携带有用的观测信息。

这就是 **Posterior Collapse（后验坍缩）**。

### 二、核心数学原理

RSSM 中通常有两个分布：

- **Prior（先验）**：$p(z_t\mid h_t)$，根据历史预测状态。
- **Posterior（后验）**：$q(z_t\mid h_t,o_t)$，结合当前观测估计状态。

KL Divergence 衡量两个分布的差异：

$$
\boxed{
D_{\mathrm{KL}}(q\|p)
=\mathbb E_{z\sim q}\left[\log\frac{q(z)}{p(z)}\right]
}
$$

训练时通常需要在预测精度和 KL 正则化之间取得平衡：

$$
\boxed{
\mathcal L=\mathcal L_{\mathrm{pred}}+
\beta D_{\mathrm{KL}}(q\|p)
}
$$

当 KL 约束过强，或解码器能够绕过潜变量完成预测时，模型可能学到：

$$
q(z_t\mid h_t,o_t)\approx p(z_t\mid h_t)
$$

甚至忽略 $o_t$ 中的新信息。

**注意：KL 接近零只是警示信号，不足以单独证明坍缩。** 在环境高度可预测时，先验与后验接近可能是正常现象。

### 三、如何防止坍缩？

DreamerV3 采用了两项重要设计：

**KL Balancing：** 通过不同的梯度路径和权重，分别训练动力学预测器与状态表征，避免一味推动编码器产生容易预测却缺乏信息的表示。

**Free Bits：** 对 KL 损失设置下限，例如：

$$
\mathcal L_{\mathrm{KL}}=\max(1,D_{\mathrm{KL}})
$$

当 KL 小于 1 nat 时，该正则项不再持续推动两个分布接近，从而给表征学习留下空间。

### 四、机器人世界模型案例

假设机器人需要预测杯子是否从夹爪中滑落。

正常的潜变量应对滑动状态变化敏感；如果表征坍缩，滑落前后的潜变量可能几乎没有区别。

科研实践中可检查：

- **潜变量方差**：是否大量维度趋于常数？
- **表征敏感性**：滑落和稳定抓取能否被区分？
- **下游预测能力**：是否能够预测接触变化与任务结果？

对于 JEPA 类确定性世界模型，也可能发生表征坍缩，但其机制不等同于概率模型的后验坍缩，通常需要针对特征方差、协方差和预测任务进行诊断。

### 五、推荐论文

1. [Lagging Inference Networks and Posterior Collapse in VAEs](<https://arxiv.org/abs/1901.05534>) — He et al., ICLR 2019。理解坍缩的训练机制。
2. [Mastering Diverse Control Tasks through World Models](<https://doi.org/10.1038/s41586-025-08744-2>) — DreamerV3，Nature 2025。重点阅读 KL Balancing 和 Free Bits。

### 六、一句话总结

> **世界模型不仅需要预测准确，还必须保证潜在表征真正保留了与环境状态和机器人决策相关的信息。**
