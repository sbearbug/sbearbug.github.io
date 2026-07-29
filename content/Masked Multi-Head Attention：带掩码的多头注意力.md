#模块 

带掩码的多头注意力用在decoder中，用于防止模型提前看到未来的信息，因为decoder的任务是预测下一个词，如果提前看到未来的信息，模型就无法进行训练了。

相关笔记
[[Attention is all you need]]：出处
[[Multi-Head Attention：多头注意力机制]]：原始多头注意力