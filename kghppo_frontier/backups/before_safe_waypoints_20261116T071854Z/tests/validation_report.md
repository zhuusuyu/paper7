# Frontier-PPO-Attention 实现验证

日期：2026-11-15；2026-11-16 补充 Ideal 训练执行器。仅进行数值测试、短流程及非交互绘图检查，未运行完整训练。

## 2026-11-16：Ideal训练＋冻结PPO评估

完整测试现为 **34 项全部通过**，耗时约 9.6 秒。新增检查覆盖：

- 先旋转再平移、实际运动时间、浮点等效低层步数、每0.2 m及终点建图。
- 连续碰撞几何及圆角、碰撞后方不产生观测、旋转和移动中途超时、经过最终目标及时终止、零位移数值稳定性。
- Ideal下无效子目标仍不运动、总奖励−101、结束当前回合且不bootstrap。
- 新训练默认Ideal、周期及手动评估始终PPO、进程仅加载一次低层。
- checkpoint仍为version1；新模型恢复沿用执行器，旧模型无配置字段时按PPO恢复，显式改变训练执行器被拒绝。
- 独立评估环境、低层冻结、严格预算、最终剩余更新和保存去重等原有回归继续通过。

命令行短流程：

```bash
python kghppo_frontier/main.py --device cpu --train-executor ideal \
  --max-high-decisions 20 --horizon 8 --batch-size 4 --epochs 2 \
  --guidance-floor-steps 10 --eval-interval-high 10 --eval-episodes 2 \
  --timeout-steps 20 --trace on --output-dir /tmp/frontier_ppo_ideal_smoke
```

实际采集20次高层决策、更新3次；第10/20次各保存并用真实冻结PPO评估2回合，没有重复最终评估。20条训练trace的executor全部为ideal，两份评估任务CSV的executor全部为ppo。训练出现一次invalid_subgoal，仍按原逻辑终止。

采样累计约0.64秒、更新0.33秒、评估0.78秒，不含初始化及全部文件写入。两次评估均100%超时；这里每回合仅允许20个低层步，不作为导航性能指标，也不据此宣称固定加速倍数。

输出：`/tmp/frontier_ppo_ideal_smoke/frontier_ppo_20261116T041152432043Z/`。本次未进行CUDA、真实Gazebo或完整训练。

以下保留首次交付时的测试记录；其中原命令在当时版本默认使用PPO训练，新版默认已改为Ideal。

## 自动测试

```bash
PYTHONDONTWRITEBYTECODE=1 /home/hnu/anaconda3/envs/turtlebot3_ws/bin/python \
  kghppo_frontier/tests/test_frontier_ppo.py
```

结果：28 项测试全部通过，耗时约 7.7 秒。

覆盖内容：

- 3966 维状态、地图编码、坐标归一化、机器人/目标标记及批量网络前后向。
- 径向动作变换、逆变换、Jacobian 与自动微分一致性、零点及大数值稳定性。
- 采样与重算联合 log probability 一致；更新使用采样时缓存的知识及下限，不重新规划。
- PPO 能更新 Actor、注意力和超网络；模仿项不更新超网络或知识分支。
- 无知识时退回原神经均值；初始下限归零后仍保留可学习知识权重。
- Frontier/已知目标/U 型回退、禁止对角穿墙、推荐点和执行点使用相同安全检查。
- 未知、占用、越界及雷达不安全点；无效子目标不运动，以 −101 总奖励终止，不进行安全缩短或替代控制。
- 到达、碰撞、超时及 rollout 边界的 GAE/bootstrap；奖励分项之和一致。
- Rollout 独立快照和紧凑存储、checkpoint 网络/优化器/随机数恢复、恢复时清空未完成 rollout。
- 五类 Sim2D 场景调用真实冻结低层；低层四模块无梯度，参数逐项不变。
- 评估继续调用 Frontier 与超网络融合、使用确定性融合均值；训练环境与未满 buffer 不被评估修改。
- 小预算保存、最终剩余更新、恢复训练及严格停止；关闭引导不构建知识控制器。
- 异常上抛和资源释放；Agg 绘图及关闭显示后继续运行。

## 独立命令行短流程

```bash
python kghppo_frontier/main.py --device cpu \
  --max-high-decisions 20 --horizon 8 --batch-size 4 --epochs 2 \
  --guidance-floor-steps 10 --eval-interval-high 10 --eval-episodes 2 \
  --timeout-steps 20 --trace on --output-dir /tmp/frontier_ppo_smoke
```

实际结果：

- 严格采集 20 次高层决策，真实冻结 PPO 执行；没有 Ideal 执行器。
- 在第 8、16 次和最终剩余样本执行 PPO 更新，共 3 次更新。
- 第 10 次保存时更新计数为 1；第 20 次最终保存时为 3。
- 第 10、20 次各评估 2 回合，CSV 恰好两行；`last.pt` 不重复占行。
- 下限归零后 trace 中 alpha 仍约为 0.50，证实没有强制关闭知识。
- 20 条训练 trace 的动作、奖励、alpha 和下限均为有限值；出现一次真实无效子目标终止，没有隐藏替代动作。
- 两次评估均为 0 成功、0 碰撞、100% 超时、0 无效子目标。这里刻意设置每回合仅 20 个低层步，结果只用于检查流程，不能衡量导航性能。
- 本次记录的采样累计约 2.89 秒、更新累计约 0.36 秒、评估累计约 0.79 秒；不包含全部进程初始化和文件写入开销，不作为完整训练性能基准。

输出：`/tmp/frontier_ppo_smoke/frontier_ppo_20261115T093633034043Z/`。

## 原实现保护及尚未验证内容

- `kghtd3_attention/` 六个原 Python 文件的 SHA-256 与本次开始时完全一致。
- 新目录的低层类与原实现通过 AST 对照；ROS 环境文件通过字节对照，未改变低层网络和 ROS 通信流程。
- 本机工具环境未提供可用 CUDA；没有完成 CUDA、真实 Gazebo、Tk 交互窗口联调，绘图仅使用 Agg。
- 未运行 20 万次完整训练或独立长评估；不宣称成功率或稳定性已经改善。
- 0.2 m 观测栅格仍可能损失窄通道信息，知识可能弃权；融合均值或随机采样也可能落在无效区域，此时按既定终止奖励处理。
- 知识在正式评估和部署中继续参与；该结果口径是融合策略，不能表述为无规划纯 Student 性能。
