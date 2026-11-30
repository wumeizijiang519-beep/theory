# 第007讲｜Flow Matching：从噪声到连续机器人动作

> 历史合订本转录拆分版，来源：[001-015-pdf-transcription.md](../archive/001-015-pdf-transcription.md)。保留现存可提取正文，不是原聊天逐字记录；图表及部分公式可能缺失，未重新核实历史论文信息。

## PDF 第 9 / 17 页

 第 007 讲｜Flow Matching：从噪声到连续机器人动作
 生成模型 / VLA

 问题背景

 Diffusion Policy 的典型多步采样会产生推理成本。Flow Matching 直接学习连接噪声和真实动作分布的连
 续速度场，为生成动作块提供另一种训练方式。

 线性条件路径

 设 x0~N(0,I)、x1 是演示动作，连续路径 x_τ=(1                  τ)x0+τx1，目标速度 u=x1      x0。训练：
 L_FM=E||v_θ(x_τ,τ,c)      (x1   x0)||   ，其中 c 表示视觉、语言、本体状态条件。

 如何生成

 推理从 x0 出发，数值积分 ODE：dx/dτ=v_θ(x,τ,c)，最终获得动作样本。可用 Euler 或其他求解器；
 采样效率取决于速度场、误差容忍度、求解步数，不能笼统保证 Flow Matching 比 DDPM 快。

 VLA 案例

 π    将视觉语言表征与生成连续动作的 Action Expert 结合，采用流匹配训练动作生成器。理解这条技术
 线有助于区分“语言视觉理解”和“动作分布建模”两项职责。

 研究启示

 比较不同生成模型时要匹配网络容量、控制频率和实际推理预算，并测量动作生成成功率、延迟与多步闭环
 稳定性。

 参考

 Lipman et al., Flow Matching for Generative Modeling. https://arxiv.org/abs/2210.02747 ; Black
 et al., π    . https://arxiv.org/abs/2410.24164

 —— 本讲结束 ——

具身智能理论学习 · 第001      015讲合订预览版                                                                    9
