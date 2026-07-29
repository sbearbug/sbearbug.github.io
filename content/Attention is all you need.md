#主线

>核心贡献 提出了Transformer架构，完全基于attention机制的encoder-decoder结构，抛弃了 RNN，给了模型更多的学习空间。 

Transformer最开始被用于翻译，但是现在已经很少使用完整的Transformer执行任务了，而是根据encoder和decoder各自的特点改良为encoder-only结构和decoder-only结构。encoder-only常被用于图像识别等分类任务，并有良好的表现，比如ViT，而decoder-only则被用于生成式任务，比如GPT。

关键组件 
- [[Scaled Dot-Product Attention：缩放点积注意力]]：基本的注意力计算单元 
- [[Multi-Head Attention：多头注意力机制]]：并行多组注意力，捕捉不同子空间的信息 
- [[Positional Encoding：位置编码]]：用三角函数编码位置信息，弥补attention没有位置感知的问题
- [[Feed Forward Networt：前馈神经网络]]：前馈神经网络，类似于MLP
- [[Masked Multi-Head Attention：带掩码的多头注意力]]：带有掩码的多头注意力，用在decoder中避免模型看见未来导致无法训练
- [[LayerNorm：层归一化]]：用于归一化
- [[residual connection：残差连接]]：用于应对在参数和层数的数量上去之后梯度消失的问题

![[Pasted image 20260727163639.png|400]]

>相关笔记
[[LoRA：Low-rank Adaptation]]：已经有了一个大模型，如何进行微调？
