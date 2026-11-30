# 第015讲｜JEPA 与 VICReg：如何防止不预测像素的表征坍缩

> 历史合订本转录拆分版，来源：[001-015-pdf-transcription.md](../archive/001-015-pdf-transcription.md)。保留现存可提取正文，不是原聊天逐字记录；图表及部分公式可能缺失，未重新核实历史论文信息。

## PDF 第 17 / 17 页

 第 015 讲｜JEPA 与 VICReg：如何防止不预测像素的表征坍缩
 自监督学习 / 潜在世界模型

 动机

 JEPA 直接预测潜在特征，而无需重建全部像素。动作条件目标可写成 P(z_t,a_t)≈sg(z_(t+1))。但如果所
 有输入都被映射为相同向量，预测损失也可能为零；仅停止梯度不能普遍排除这一解。

 VICReg 三项约束

 L_VICReg=λL_inv+μL_var+νL_cov。Invariance 让相关视图表示一致；Variance 对每个特征维度的跨样
 本标准差施加下限；Covariance 惩罚不同维度的冗余相关性。三者分别抑制视图差异、整体坍缩和冗余表征。

 关键理论边界

 方差非零不代表保留了控制相关变化。表征可能很好地区分背景纹理，却不能感知物体是否滑落。需要使用
 动态状态可解码性、对动作与接触变化的敏感性及闭环成功率进行验证。

 2026 新论文案例

 MotionJEPA（2026年9月预印本）关注 Temporal Feature Collapse——潜在表示忽视快速变化。它引入差分
 视觉信息的辅助约束 DISReg，促进动态信息保留。论文报告在其控制环境与干扰配置中，多步规划性能改善
 ；这些结果不能直接视为真实机器人普遍提升。论文：https://arxiv.org/abs/2609.23881；原作者方法图
 ：https://mkarmann.github.io/motion-jepa-project-page/static/images/framework.png

 科研启示

 针对 JEPA 世界模型至少监测 latent 方差、不同维度相关性、预测步数上的误差增长、动作敏感性和任务
 成功率，避免仅以对齐损失下降作为方法成功的结论。

 参考

 Bardes et al., VICReg. https://arxiv.org/abs/2105.04906 ; Assran et al., I-JEPA.
 https://arxiv.org/abs/2301.08243

 —— 本讲结束 ——

具身智能理论学习 · 第001     015讲合订预览版                                                       17
