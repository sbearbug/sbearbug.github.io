#方法
RLHF，即Reinforcement Learning from Human Feedback，基于人类反馈的强化学习，是一种对齐的方法。大致分三步
- 收集人类反馈（标注员对回答进行两两比较、排序）
- 把这些反馈训练成一个可以自动打分的reward model（把"人类反馈"转化成一个可以被优化的数值信号）
- 用强化学习算法（比如PPO）去优化策略模型，让它朝着reward model打分更高的方向走

具体实践
[[PPO：近段策略优化]]