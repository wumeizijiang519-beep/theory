# 第005讲｜Behavior Cloning、Covariate Shift 与 DAgger

> 历史合订本转录拆分版，来源：[001-015-pdf-transcription.md](../archive/001-015-pdf-transcription.md)。保留现存可提取正文，不是原聊天逐字记录；图表及部分公式可能缺失，未重新核实历史论文信息。

## PDF 第 7 / 17 页

 第 005 讲｜Behavior Cloning、Covariate Shift 与 DAgger
 模仿学习 / 长时序决策

 研究动机

 行为克隆把专家示范 (o,a) 作为监督训练样本；但机器人部署后，动作将改变下一步观测。一次小错误使机
 器人进入专家很少访问的状态，后续预测可能越来越差。

 监督目标

 标准 BC：min_θ E_(o,a)~D_E[L(π_θ(o),a)]。确定性 MSE 回归往往拟合条件均值；当同一观测对应左右
 绕行两种动作时，均值可能撞上障碍物。概率策略、CVAE、Diffusion Policy 可以建模多峰分布，但不自动
 解决部署后的分布偏移。

 为什么误差累积

 训练状态来自 d_(π_E)，部署状态来自 d_(π_θ)，通常两者不同。在特定有界损失、专家代价与耦合分析
 假设下，经典最坏情况行为克隆任务代价劣化可呈 O(T                        ε)；不能把这个上界当作实际任务都按平方退化。

 DAgger 机制

 迭代地让当前策略访问状态，再请专家为这些状态标注正确动作，把新样本聚合到数据集。使用在自身诱导
 分布上的模仿损失，有望在相关无遗憾在线学习假设下得到 O(Tε) 型的任务长度依赖。实际真机还需接管、
 安全限制及数据标注预算。

 实验建议

 分别比较普通成功演示、加入受控扰动、失败恢复演示和 DAgger。除了离线动作预测误差，还应报告闭环成
 功率、扰动恢复率、失败发生阶段及额外专家标注数量。

 参考

 Ross et al. (2011), A Reduction of Imitation Learning and Structured Prediction to No-Regret
 Online Learning. https://proceedings.mlr.press/v15/ross11a.html

 —— 本讲结束 ——

具身智能理论学习 · 第001     015讲合订预览版                                                                   7
