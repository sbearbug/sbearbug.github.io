#主线 

## 核心问题
传统 RLHF 依赖人类写的推理示范（SFT 数据），模型推理能力的天花板被人类推理能力卡死。能不能跳过人类示范，直接用 RL 让模型自己学会推理？

## 两个模型

### DeepSeek-R1-Zero
纯 RL，不做 SFT，直接在基座模型上训练
- Reward 极其简单：答对给分，格式对给分，不用 neural reward model
- 涌现出自我验证、反思、策略切换等复杂推理行为
- AIME 准确率从 15.6% → 71.0%
- 回答长度在训练过程中自发增长（模型自己学会了"想更久"）
- 问题：可读性差，中英文混杂

### DeepSeek-R1
针对 R1-Zero 的问题设计的完整 pipeline，四个阶段：
1. [[Cold Start SFT]] - 几千条数据，只教格式和可读性，不教"怎么推理"
2. [[第一轮 RL]] - rule-based reward + 语言一致性奖励
3. [[Rejection Sampling + SFT]] - 筛选高质量生成 + 加入非推理数据
4. [[第二轮 RL]] - rule-based reward（推理）+ reward model（非推理），最终对齐

## 关键技术

### [[GRPO]]
取代 PPO 的新 RL 算法，核心改动：砍掉 value function
- 同一个问题采样一组回答（如 16 个），组内互相比较算 advantage
- advantage = (该回答得分 - 组内均值) / 组内标准差
- 省掉了训练一个和策略模型同样大的 value network 的开销
- 在长思维链场景下比 PPO 更实用（value function 在长 CoT 下几乎没法训）

### [[可验证奖励 (RLVR)]]
- 推理任务：rule-based reward，数学题比对答案、代码题跑测试用例
- 非推理任务：才使用 reward model（和 InstructGPT 一样的思路）
- 刻意避免用 neural reward model 评估推理任务，防止 reward hacking

### [[蒸馏]]
- 用 R1 生成约 80 万条长思维链数据
- 对 Qwen、Llama 系列小模型做 SFT（纯监督，不做 RL）
- 效果：7B 蒸馏模型超越 GPT-4o，14B 超越 QwQ-32B
- 结论：大模型的推理能力可以通过蒸馏传给小模型，比直接在小模型上做 RL 更高效

## 关键发现
- "Aha moment"：R1-Zero 训练中自发出现拟人化的反思行为
- 纯 RL 可以涌现推理能力，不需要人类先示范
- 但纯 RL（R1-Zero）可读性差，实际部署仍需 SFT 配合
- 蒸馏比直接在小模型上做 RL 效果更好且成本更低

## 和其他论文的关系
- 基座模型架构：[[Transformer]]（[[Attention Is All You Need]]）
- 对齐方法对照：[[InstructGPT]] 的 RLHF 三阶段是 R1 的起点和对照组
- R1 第二轮 RL 的非推理部分复用了 [[RLHF]] 的思路
- 微调范式：[[LoRA]] 解决的是低成本适配，蒸馏解决的是能力传递，互补
- RL 算法演进：[[PPO]] → [[GRPO]]（砍掉 value function）
- Reward 范式演进：[[RLHF]]（人类反馈）→ [[RLVR]]（可验证奖励）