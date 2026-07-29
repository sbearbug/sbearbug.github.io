#对比
PPO和GRPO的完整公式实际上非常相似，
PPO$$\frac{1}{|D|}\sum_{(x,y)\in D}\min\left(\frac{\pi^{RL}_\phi(y|x)}{\pi^{RL}_{\phi_{old}}(y|x)}\hat{A}, \ \text{clip}\left(\frac{\pi^{RL}_\phi(y|x)}{\pi^{RL}_{\phi_{old}}(y|x)}, 1-\varepsilon, 1+\varepsilon\right)\hat{A}\right) + \gamma E_{x\sim D_{pretrain}}[\log(\pi^{RL}_\phi(x))]$$
GRPO
$$
\frac{1}{G}\sum_{i=1}^{G}
\left(
\min
\left(
\frac{\pi_\theta(o_i|q)}
{\pi_{\theta_{\mathrm{old}}}(o_i|q)}
A_i,
\operatorname{clip}
\left(
\frac{\pi_\theta(o_i|q)}
{\pi_{\theta_{\mathrm{old}}}(o_i|q)},
1-\varepsilon,
1+\varepsilon
\right)
A_i
\right)
-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
\right)
$$


两者的主要区别在于，PPO靠训练一个value function来估计 baseline，而GRPO直接砍掉了value function，靠同一问题采样一组回答、组内比较来估计baseline。GRPO的本质是"用统计代替预测"。

## 对比表

| | PPO | GRPO |
|---|---|---|
| Advantage 怎么算 | reward 减去 value function 预测值 | 组内 (r_i - mean) / std |
| 需要 value function？ | 需要，且通常和策略模型一样大 | 不需要 |
| 额外训练开销 | 要单独训练一个 value network | 省掉这部分,但每题要采样一组（如16个）回答 |
| 长思维链场景表现 | value function 很难训（中途可能反悔/推翻结论，难预测最终得分） | 天然适配，不需要预测中间状态 |
| 共同点 | 都有 min-clip 机制限制更新幅度、都有 KL 惩罚防止偏离参考模型 | 同上 |
| 提出/应用场景 | InstructGPT（RLHF 对齐） | DeepSeekMath → DeepSeek-R1（推理增强） |

## 结构上的相似性
两者的目标函数都是同一个模板：
`min(ratio·A, clip(ratio, 1-ε, 1+ε)·A) - β·KL惩罚`
唯一的本质差异就在于优势值怎么来。

## GRPO换来的代价
省掉value function不是没有成本，换来的是必须对同一个问题采样多个回答才能算优势值，如果只采样1个,标准差为0,公式会直接崩溃。所以GRPO用推理时的采样开销,换取了训练时的计算开销。

## 相关笔记
[[GRPO：组相对优化策略]]
[[Reward Model：奖励模型]]
[[Instruct GPT]]
[[DeepSeek-R1]]