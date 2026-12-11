# Frontier-PPO-Attention 实现验证

日期：2026-11-15；2026-11-16 补充 Ideal 执行器，以及安全子目标version2流程。仅进行数值测试、短流程及非交互绘图检查，未运行完整训练。

## 2026-11-16：安全子目标 version2

**41项测试全部通过**，耗时约9.7秒。新增测试覆盖同一距离场的路径外安全候选、窄通道5000014、批量/逐点安全检查一致性、未知/占用/越界/雷达不安全/半径等约束、固定12次二分和最小半径非凸区域、有效点不被替换、修正后奖励及原采样概率比一致、共同到点半径、至少一个动作窗口和终点出现事件。原有PPO梯度、GAE、保存恢复、评估隔离及冻结低层检查继续通过。

新checkpoint为`FRONTIER_PPO_ATTENTION` version2，version1被拒绝续训，仅允许明确标为`safe_waypoints_v2 / diagnostic_v1=True`的诊断评估。低层权重和网络未修改。

### 同一旧模型的固定失败任务诊断

使用`runs/frontier_ppo_20261116T041524314694Z/high_120000.pt`，高层和低层参数均不更新，CPU确定性融合策略、冻结PPO执行、每回合800个低层步。旧流程直接运行源码快照，新流程运行当前源码，任务seed和传感器随机种子一致。

| 场景/seed | 原流程 | 新流程 | 新流程剩余距离 | 安全修正次数 |
|---|---|---|---:|---:|
| rooms / 5000017 | 第4次决策因unknown终止 | 20次决策后超时 | 0.676 m | 1 |
| door / 5000018 | 第4次决策因lidar_unsafe终止 | 成功，16次决策 | 0.089 m | 2 |
| narrow / 5000014 | 第14次决策因lidar_unsafe终止 | 成功，11次决策 | 0.096 m | 3 |
| dead_end / 5000006 | 54次决策后超时 | 成功，13次决策 | 0.069 m | 0 |

窄通道Teacher有效率从14.3%变为100%，初始状态找到原来路径节点之外的安全推进点。新流程共6次安全修正，均对原状态通过同一安全检查；最大修正距离约1.039 m，不能把这些动作说成原神经提案始终安全。多房间任务依然超时，说明尚未解决全部导航失败。

这些任务是已知失败样例，不是独立测试集；结果只证明故障复现和流程修复，不能宣称新训练成功率为75%，也不能与原20任务验证分数直接比较。

- 原源码：`backups/before_safe_waypoints_20261116T071854Z/`，包含文件SHA-256清单。
- 诊断原始记录：`/tmp/frontier_before_safe_waypoints.json`、`/tmp/frontier_after_safe_waypoints.json`。
- 诊断脚本：`/tmp/diagnose_frontier_safe_waypoints.py`，分别用`--source`指定源码快照或当前目录，`--output`保存记录。

### version2命令行短流程

运行20次Ideal高层决策，horizon8、batch4、epochs2，第10/20次各保存并以冻结PPO评估2回合，timeout_steps20。实际产生20条训练trace、3次PPO更新、两行模型指标；新checkpoint为version2。训练记录1次无效提案并成功修正，累计计数与trace一致。采样累计约0.81秒、更新0.35秒、评估0.78秒。两次极短评估均超时，不作为性能数据。

输出：`/tmp/frontier_ppo_safe_smoke/frontier_ppo_20261116T073051527318Z/`。命令与上一个Ideal短流程相同，仅输出目录改为`/tmp/frontier_ppo_safe_smoke`。

本次未运行完整训练、CUDA、真实Gazebo或Tk交互联调。以下保留之前版本的历史验证记录，其version1恢复及无效点处理描述不代表当前version2行为。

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
