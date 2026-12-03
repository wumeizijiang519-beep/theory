# 第015讲｜JEPA 与 VICReg：不预测像素，世界模型如何避免表征坍缩？

> 由原讲义正文恢复；交互图以数据表呈现。部分原对话图组和内联引文未能恢复，历史论述未逐条复核。

(世界模型 × 自监督学习) 2026 年 10 月 28 日 · 难度 ★★★★☆ · 约 4 分钟

### 一、背景与动机

上一讲介绍了 Posterior Collapse。今天讨论另一类问题：**JEPA 不需要重建图像，只预测潜在表示，那么如何防止所有图像都被编码成相同向量？**

这对于机器人世界模型尤其重要：即使潜在预测误差很低，模型也可能遗漏物体运动、接触变化等控制所需的信息。

### 二、核心理论：JEPA

JEPA（Joint-Embedding Predictive Architecture）学习在潜在空间预测目标，而不是生成未来像素。

对动作条件世界模型，可以简化表示为：

$$
\boxed{
\mathcal L_{\mathrm{JEPA}}
=
\left\|P_\phi(z_t,a_t)-\operatorname{sg}(z_{t+1})\right\|_2^2
}
$$

其中 $z_t=E_\theta(o_t)$，$P_\phi$ 是预测器，$\operatorname{sg}$ 表示停止梯度。

但这个损失存在平凡解：所有观测均映射成同一个向量，预测误差也可以为零。停止梯度本身并不能普遍保证避免坍缩。

### 三、VICReg 如何解决？

VICReg 提出三个互补约束：

$$
\boxed{
\mathcal L_{\mathrm{VICReg}}
=
\lambda\mathcal L_{\mathrm{inv}}
+\mu\mathcal L_{\mathrm{var}}
+\nu\mathcal L_{\mathrm{cov}}
}
$$

- **Invariance**：同一对象的不同视图应具有相似表示。
- **Variance**：要求各特征维度在样本批次中保持足够变化，防止整体坍缩。
- **Covariance**：抑制不同维度的冗余相关性，让表示更丰富。

这三个约束的分工是：**对齐语义、保持信息变化、降低特征冗余。** 

不过，非坍缩不代表保留了全部控制相关特征。模型仍可能偏爱缓慢变化的背景，忽视快速运动的物体。

---

### 四、最新论文案例：MotionJEPA

(2026 年 9 月) Oxford、vivo 等机构 · arXiv 预印本

**[MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space](<https://arxiv.org/abs/2609.23881>)**



*原对话图组待补。*



论文 Figure 2：MotionJEPA 的 JEPA 预测分支与 DISReg 动态表征约束。[查看作者发布的原始方法图](<https://mkarmann.github.io/motion-jepa-project-page/static/images/framework.png>)

**论文解决什么问题？**

传统 JEPA 即使通过方差正则避免了常数坍缩，仍可能出现 Temporal Feature Collapse，即快速变化特征被抑制。

MotionJEPA 提出 DISReg，利用相邻图像的差分编码作为辅助监督，要求潜在状态保留视觉变化信息。它采用 SIGReg 而非直接使用 VICReg，但遵循相同的显式防坍缩思想。

**关键实验结果：**

50 步规划 · IDM 基线

# 59.3%

50 步规划 · MotionJEPA

# 70.3%

四个控制环境、静态背景干扰条件下的平均规划成功率，提高 11.0 个百分点；并非真机实测。

### 五、对机器人世界模型的科研启示

对于 VLA 和动作条件世界模型，建议同时检查**潜变量方差、维度间相关性、运动信息的可解码性，以及多步预测后的规划效果**。

不能仅凭低 latent prediction loss 判定世界模型有效。

### 六、延伸阅读

[VICReg — Bardes et al., ICLR 2022](<https://arxiv.org/abs/2105.04906>)

[I-JEPA — Assran et al., ICCV 2023](<https://arxiv.org/abs/2301.08243>)

### 七、一句话总结

> **JEPA 负责学习预测未来的表示，VICReg 等正则化方法防止表征退化，而 MotionJEPA 进一步说明：防止整体坍缩还不够，必须保留对机器人控制有价值的动态信息。**
