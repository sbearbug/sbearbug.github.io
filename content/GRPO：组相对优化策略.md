#模块
## 论文描述

GRPO，即Group Relative Policy Optimization，组相对优化策略，是一种强化学习算法。
对于每个问题$q$，GRPO从旧策略$\pi_{\theta_{old}}$，即本轮更新开始前用来生成这批回答的旧策略模型中采样一组输出$\{o_1,o_2,\cdots,o_G\}$，然后通过最大化如下目标来优化策略模型$\pi_{\theta}$：
$$
公式一：
\begin{aligned}
\mathcal{J}_{\mathrm{GRPO}}(\theta)
&=
[\mathbb{E}_{q\sim P(Q),\{o_i\}_{i=1}^{G}\sim \pi_{\theta_{\mathrm{old}}}(O|q)}]
\\
&\frac{1}{G}\sum_{i=1}^{G}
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
\end{aligned}


$$
其中KL项按照下列形式估计：
$$
公式二：
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
=
\frac{\pi_{\mathrm{ref}}(o_i|q)}
{\pi_\theta(o_i|q)}
-
\log
\frac{\pi_{\mathrm{ref}}(o_i|q)}
{\pi_\theta(o_i|q)}
-
1
$$
这里的$\pi_{ref}$是参考策略模型，通常是训练起点，保持不变，用来防止训练跑太远，$\varepsilon$和$\beta$是超参数，在原论文中分别设为0.1和0.001，$A_i$是优势值。优势值由同组输出对应的奖励$\{r_1,r_2,\cdots,r_G\}$计算得到：
$$
公式三：
A_i=
\frac{
r_i-\mathrm{mean}(\{r_1,r_2,\cdots,r_G\})
}{
\mathrm{std}(\{r_1,r_2,\cdots,r_G\})
}
$$
## 每个公式在做什么？
### 公式一
整体结构是：目标函数是要最大化的东西，分成三大块加起来：
$$
\frac{1}{G}\sum_{i=1}^{G}(\min(...)-\beta D_{\mathrm{KL}}(...))
$$
第一块：外层的$\frac{1}{G}\sum_{i=1}^{G}$

这就是对同一个问题采样出来的$G$个回答,把每个回答算出来的值加起来求平均。对每个问题$q$，GRPO 会让当前模型生成$G$个不同的候选回答（比如论文里$G=16$）,后面这一整个式子就是对这16个回答分别算一遍,再取平均。

第二块：$\min\left(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\mathrm{old}}}(o_i|q)}A_i,\operatorname{clip}\left(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\mathrm{old}}}(o_i|q)},1-\varepsilon,1+\varepsilon\right)A_i\right)$，照搬的PPO的核心机制

比值$\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\mathrm{old}}}(o_i|q)}$ 表示的是当前正在更新的策略模型，相比刚才用来生成这批样本的旧策略，对这个回答$o_i$的偏好涨了还是跌了。如果这个回答的效果好（即$A_i$的值是正的），那么应该希望这个比值大于1，也就是说新模型应该更加偏好这个回答。如果效果差，那么应该希望这个比值小于1。

clip是一个函数，clip(x, a, b)表示给一个数x，如果x在区间$[a,b]$内就返回x，如果大于b就返回b，小于a就返回a，相当于通过截取直接把x的范围限死在$[a,b]$区间内。公式中这个clip就是把比值的范围限在$[1-\varepsilon,1+\varepsilon]$，在和外面那个min函数的配合下，clip能够防止模型因为某个回答的优势值过大而导致一次参数更新过猛，从而训练不稳定甚至崩掉。

同时，min函数的作用也不只是限制参数更新过猛。在优势值为正时，min确实是用来限制步幅的，但当优势值为负时，min函数会取出绝对值更大的那个。也就是说，min函数能时模型不会因为比值涨的特别猛就获得额外的奖励，因为收益上限被锁死了，但一旦比值该降的时候涨的太猛，min就会使模型收到全部的惩罚，而不会因为clip的存在降低惩罚程度，这个设计是为了防止模型"钻空子"式地过度自信更新。

第三块：$-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})$ 这就是[[PPO：近段策略优化]]中的KL惩罚项，减去$\beta$倍的KL散度，防止当前模型和参考模型差太远。$D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})$表示的是当前策略模型和参考策略模型之间的KL散度（衡量两者差多少）

### 公式二 

$D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})=\frac{\pi_{\mathrm{ref}}(o_i|q)}{\pi_\theta(o_i|q)}-\log\frac{\pi_{\mathrm{ref}}(o_i|q)}{\pi_\theta(o_i|q)}-1$就是用来计算公式一种第三块的DL散度的具体公式。
传统的KL散度定义需要对整个概率分布积分，计算量很大。这个式子只需要用采样到的这一个具体的$o_i$代进去算，是一个**无偏、方差小的近似估计**，工程上更省事。这一整块的作用就是"衡量当前策略和参考策略差多少"，数值上永远≥0，越大代表差得越多。相比于PPO中那种简单的DL散度算法，这里的算法可以是算出来的值衡为非负数并且方差更小。

### 公式三

$A_i=\frac{r_i-\mathrm{mean}(\{r_1,r_2,\cdots,r_G\})}{\mathrm{std}(\{r_1,r_2,\cdots,r_G\})}$就是公式一种的优势值$A_i$的计算公式，也是GRPO拿来替代PPO的value function的核心操作。$r_i$就是第i个回答实际拿到的reward（比如数学题答对是1，答错是0），而mean和std则分别代表这一组$G$个回答$\{r_1,r_2,\cdots,r_G\}$的reward的平均值和标准差。所以这个公式实质上就是用第i个回答的reward减去所有回答的平均值再除以标准差归一化，得到一个该回答的reward值和平均水平之间的差距作为优势值。

假设一道数学题,模型生成了16个候选答案，其中10个答对了（reward=1），6个答错了（reward=0）。平均值大概是0.625，那答对的那些回答，$A_i$就是正的（比平均水平好），答错的那些$A_i$就是负的（比平均水平差）。除以标准差是进行归一化，让不同问题、不同reward尺度之间的advantage可以放在同一个量级上比较，不会因为某道题所有人都答对了导致方差太小而使得advantage数值失真。

### 公式整体的含义
对同一个问题采出$G$个回答 → 用组内比较算出每个回答比平均水平好还是差（公式三）→ 对好的回答提高生成概率、对差的回答降低生成概率，但每一步更新的力度要被clip函数卡住不能太猛（公式一的min-clip部分）→ 同时不能让新策略和最初的参考策略差太远（公式一最后的KL惩罚，具体算法用公式二给出）

相关笔记：
[[PPO：近段策略优化]]：InstructGPT中用的强化学习公式
[[PPO vs GRPO]]：PPO和GRPO两种强化学习方式的比较
[[DeepSeek-R1]]：出处