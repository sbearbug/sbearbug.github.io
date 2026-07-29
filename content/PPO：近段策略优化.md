#模块
强化学习优化，用的算法是PPO(Proximal Policy Optimization)，公式为

$$\
\operatorname{objective}(\phi)
=
\mathbb{E}_{(x,y)\sim D_{\pi_\phi^{\mathrm{RL}}}}
\left[
r_\theta(x,y)
-
\beta
\log\left(
\frac{
\pi_\phi^{\mathrm{RL}}(y\mid x)
}{
\pi^{\mathrm{SFT}}(y\mid x)
}
\right)
\right]
+
\gamma
\mathbb{E}_{x\sim D_{\mathrm{pretrain}}}
\left[
\log\left(
\pi_\phi^{\mathrm{RL}}(x)
\right)
\right]
\
$$

这个式子的目标是**最大化**，并且是由多块拼在一起的：

**第一块：$r_\theta(x, y)$**

这是最直观的部分——就是刚才训练好的 reward model 给这个回答打的分。

**第二块：$-\beta \log\frac{\pi^{RL}_\phi(y|x)}{\pi^{SFT}(y|x)}$，也就是 KL 惩罚项**

$\pi^{RL}_\phi$表示的是正在训练、不断更新的模型，而$\pi^{SFT}$则是训练开始前那个SFT模型（固定不动，当作参照）。这个比值 $\frac{\pi^{RL}_\phi(y|x)}{\pi^{SFT}(y|x)}$ 衡量的是：**当前模型生成这个回答的概率，相比原来的 SFT 模型，涨了还是跌了**。

为什么要惩罚这个？因为 reward model 不是完美的裁判，它是拿有限的人类偏好数据训出来的一个"近似"。如果不加约束，模型会想尽办法钻 reward model 的空子——比如发现某种奇怪的重复句式能骗到高分,就疯狂输出这种句式，语言本身可能变得语无伦次，只是恰好"骗"到了 reward model 的高分。这个现象叫 **reward hacking / over-optimization**。

**第三块：$\gamma E_{x \sim D_{pretrain}}[\log(\pi^{RL}_\phi(x))]$，也就是 PPO-ptx 部分**

这个是在纯 RLHF（也就是 PPO）基础上加的补丁。论文里发现单纯做PPO之后，模型在一些公开NLP数据集上的表现反而下降了。而这一项做的事情就是：训练的时候顺便掺一点原始预训练数据进去，让模型继续做"预测下一个词"这个老本行的练习，别把之前预训练学到的东西忘光。$\gamma$ 控制掺多少。这个组合被称为PPO-ptx(pretraining mix),如果$\gamma = 0$就是纯PPO。

**串起来看整个公式在做什么**：

让模型在"讨好 reward model 拿高分"（第一项）、"别和原来的自己差太远"（第二项，KL 惩罚）、"别忘了自己本来会的东西"（第三项，预训练混合）这三股力量之间找平衡。

> [!warning] 这里的PPO是强化学习，$\mathbb{E}_{(x,y)\sim D_{\pi_\phi^{\mathrm{RL}}}}$中就可以看出来，不是和之前的reward model一样从dataset中取样本，而是从当前的模型中取样本。也就是说，取出来的样本是会变化的，因为模型本身在不断的更新，因此这是个强化学习的过程，也就是无监督学习，和之前的监督学习不同。

相关笔记
[[Instruct GPT]]：出处
[[GRPO：组相对优化策略]]：后续的优化
[[PPO vs GRPO]]：对比

备注：
InstructGPT中写的PPO忽略了PPO怎么用reward更新参数这一部分，只写了reward是怎么定义的，把这两个部分合并后的公式为
$$L^{CLIP+KL+ptx}(\phi) = \frac{1}{|D|}\sum_{(x,y)\in D}\min\left(\frac{\pi^{RL}_\phi(y|x)}{\pi^{RL}_{\phi_{old}}(y|x)}\hat{A}, \ \text{clip}\left(\frac{\pi^{RL}_\phi(y|x)}{\pi^{RL}_{\phi_{old}}(y|x)}, 1-\varepsilon, 1+\varepsilon\right)\hat{A}\right) + \gamma E_{x\sim D_{pretrain}}[\log(\pi^{RL}_\phi(x))]$$

