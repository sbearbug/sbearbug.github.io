#模块
语言一致性奖励是为了解决DeepSeek-R1-Zero中语言混杂问题而采取的措施。其计算方式为模型输出的推理链中目标语言次数所占比例，比例越高说明语言越纯净，奖励越高
$$
Reward_{language}=\frac{Num(Words_{target})}{Num(Words)}
$$
语言一致性奖励会被同时应用于推理数据和非推理数据，并直接加入最终奖励。

相关笔记
[[DeepSeek-R1]]：出处