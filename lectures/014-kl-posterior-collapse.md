# 第014讲｜KL Divergence 与 Posterior Collapse

> 历史合订本转录拆分版，来源：[001-015-pdf-transcription.md](../archive/001-015-pdf-transcription.md)。保留现存可提取正文，不是原聊天逐字记录；图表及部分公式可能缺失，未重新核实历史论文信息。

## PDF 第 16 / 17 页

 第 014 讲｜KL Divergence 与 Posterior Collapse
 概率世界模型 / 表征学习

 动机

 概率潜变量模型的训练损失可能持续下降，但解码器或其他网络绕过 z_t 完成预测，使潜变量忽略新观测；
 这种后验坍缩会破坏状态表征能力。

 KL 与训练目标

 D_KL(q||p)=E_(z~q)[log(q(z)/p(z))]。常见目标 L=L_pred+βD_KL(q||p)。如果先验后验过度贴合，且预
 测模块能绕开 z，就可能失去传递新观测信息的通路。

 判定注意

 KL 接近零并不总是错误：若状态本来可从历史准确预测，两个分布接近是合理的。诊断需要结合潜变量敏感
 性、下游预测、状态信息保留程度和不同干预下的结果。

 缓解策略

 Free Bits：低于阈值的 KL 项不给持续压缩压力。KL balancing：通过不同权重或停止梯度路径平衡
 prior 与 posterior 的学习。还可使用解码器限制、训练调整和表征诊断；不同方法需以具体目标函数为准。

 与 JEPA 的区别

 概率模型后验坍缩与确定性 JEPA 表征坍缩是相关但不同的现象。JEPA 即使拥有很低的预测误差，也可能学
 到常数潜在表示，需另行检查方差和表征多样性。

 参考

 He et al., Lagging Inference Networks and Posterior Collapse in VAEs.
 https://arxiv.org/abs/1901.05534 ; DreamerV3. https://arxiv.org/abs/2301.04104

 —— 本讲结束 ——

具身智能理论学习 · 第001     015讲合订预览版                                                     16
