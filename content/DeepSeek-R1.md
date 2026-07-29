#主线 

## 核心问题

传统 RLHF 依赖人类写的推理示范（SFT 数据），模型推理能力的天花板被人类推理能力卡死。能不能跳过人类示范，直接用 RL 让模型自己学会推理？

## 两个模型

### DeepSeek-R1-Zero
纯 RL，不做 SFT，直接在基座模型上训练
- Reward 极其简单：答对给分，格式对给分，不用基于模型的奖励
- 涌现出自我验证、反思、策略切换等复杂推理行为
- AIME 准确率从 15.6% → 71.0%
- 回答长度在训练过程中自发增长（模型自己学会了"想更久"）
- 问题：回答的可读性差，中英文混杂

**核心模块**

[[GRPO：组相对优化策略]]
取代 PPO 的新 RL 算法，核心改动：砍掉 value function
- 同一个问题采样一组回答（如 16 个），组内互相比较算 advantage
- advantage = (该回答得分 - 组内均值) / 组内标准差
- 省掉了训练一个和策略模型同样大的 value network 的开销
- 在长思维链场景下比 PPO 更实用（value function 在长 CoT 下几乎没法训）

[[rule-based reward：基于规则的奖励]]
- 推理任务：rule-based reward，数学题比对答案、代码题跑测试用例
- 非推理任务：才使用 reward model（和 InstructGPT 一样的思路）
- 刻意避免用 neural reward model 评估推理任务，防止 reward hacking

### DeepSeek-R1

为了解决DeepSeek-R1-Zero的问题设计的完整流水线，流程为：
1.Cold Start SFT
仅几千条数据，只教格式和可读性，不教"怎么推理"

2.第一轮RL：目标是提升推理能力，同时解决DeepSeek-R1-Zero的可读性问题
在已经经过冷启动SFT之后，重复在DeepSeek-R1-Zero中的RL。但不同的是，这次还加入了语言一致性奖励。
另外，裁剪比率在训练中起到了关键的作用，较低取值会导致大量token梯度被截断，从而降低模型性能，而较高取值则会引起训练不稳定。

3.Rejection Sampling + SFT：筛选高质量生成 + 加入非推理数据

4.第二轮RL：目标是全面对齐，同时不丢失已经练出来的推理能力
在这一部分中，最终的reward变成了三种reward的组合
$$
Reward=Reward_{reasoning}+Reward_{general}+Reward_{language}
$$
$$
Reward_{reasoning}=Reward_{rule}
$$
$$
Reward_{general}=Reward_{reward\_model}+Reward_{format}
$$
对于推理数据，依旧和在DeepSeek-R1-Zero中一样，采取基于规则的奖励。而对于非推理数据，则采用有用性奖励模型和安全性奖励模型来进行基于模型的奖励。

**关键模块**

[[helpful reward model：有用性奖励模型]]：奖励回答的有用性

[[safety reward model：安全性奖励模型]]：奖励回答的安全性

[[language consistency reward：语言一致性奖励]]：奖励语言的一致性

## 关键技术
### [[蒸馏]]
- 用 R1 生成约 80 万条长思维链数据
- 对 Qwen、Llama 系列小模型做 SFT（纯监督，不做 RL）
- 效果：7B 蒸馏模型超越 GPT-4o，14B 超越 QwQ-32B
- 结论：大模型的推理能力可以通过蒸馏传给小模型，比直接在小模型上做 RL 更高效

## 关键发现
- "Aha moment"：DeepSeek-R1-Zero训练中自发出现拟人化的反思行为
- 纯 RL 可以涌现推理能力，不需要人类先示范
- 但纯 RL（R1-Zero）可读性差，实际部署仍需 SFT 配合
- 蒸馏比直接在小模型上做 RL 效果更好且成本更低

## 和其他论文的关系
- 对齐方法对照：[[Instruct GPT]] 的 RLHF 三阶段是 R1 的起点和对照组
- R1 第二轮 RL 的非推理部分复用了 [[RLHF：基于人类反馈的强化学习]] 的思路
- RL 算法演进：[[PPO：近段策略优化]] → [[GRPO：组相对优化策略]]（砍掉 value function）
- Reward 范式演进：[[RLHF：基于人类反馈的强化学习]]（人类反馈）→ [[rule-based reward：基于规则的奖励]]（可验证奖励）
- [[RLAIF：基于AI的强化学习]]