# Frontier知识约束TD3 v5 验证报告

日期：2026-11-14。仅修改kghtd3_attention，旧源码/配置/测试已备份到 `backups/20261114T145950777903Z/`，附SHA256清单。未操作训练进程或删除旧模型、旧运行记录。

## 实现范围

- 原3966维状态、地图标记/雷达编码、连续动作、安全缩短、Frontier/Dijkstra Teacher、奖励、场景、低层与ROS通信保持。
- 前50000次Ideal模仿预训练：Critic及其优化器不更新，Actor只做有效标签BC；按policy_delay更新，阶段结束完成一次BC更新，不重复已到期的更新。
- 严格在50000次交互后切换：清空Replay索引/计数（复用原数组，不重新分配），保留Actor及其Adam状态，同步目标Actor，阶段改为ppo。Critic及优化器为未经Ideal训练的初始状态。
- 未结束的Ideal回合以phase_switch截断，不冒充超时，不记录不完整episode reward；下一训练动作前reset环境和观测地图。自然结束的回合正常统计。
- 后150000次全部由原冻结PPO执行。Critic只使用新PPO经验做SmoothL1(beta=1) TD更新，保留双Critic最小目标、目标平滑、时长折扣、延迟Actor及软更新。
- Teacher实际动作概率g保持5万～12万线性退出；BC系数改为0.1+0.4g。12万后Teacher只提供训练标签，不接管动作，Actor同时接受RL和弱BC梯度；无标签只做RL。
- 10%确定性Student纠正回合保留，其执行器按当前阶段选择。guidance off从第0次直接PPO纯TD3，不创建Teacher。
- checkpoint为FRONTIER_TD3 version5，保存stage、imitation_updates、Critic/Actor更新、Replay、优化器、随机状态和原有统计；旧高层不隐式迁移。删除旧--high-train-executor入口，由阶段自动选择执行器。
- 保持每万次保存后20回合纯Actor＋PPO评估、现有CSV排序。新增BC更新计数和终止样本Q误差/无效动作正Q比例；不增加网络、门槛、Q裁剪或自动回滚。

## 基本测试

`python tests/test_td3.py`：**42项通过，CPU约21.9秒**。

关键证据：

1. Ideal预训练时将当前Critic、Q1和目标Critic均设置为“调用即报错”，更新通过；Actor发生改变，Critic/目标Critic逐项不变，Critic Adam状态为空。
2. 切换保留Actor及Adam动量，目标Actor与当前Actor逐项相等；Replay清空，原地图/雷达数组对象未替换，空Replay保存不暴露旧数据。
3. PPO阶段重新warmup后才更新；Huber TD数值、双Critic最小目标、终止/时间截断bootstrap、实际提案输入和tau软更新均通过。
4. g=0后有效标签仍有非零BC梯度，且该梯度只到Actor；imitation-final=0时旧NaN标签不被读取，loss有限；无标签batch只计算RL。
5. g=0后的训练确实查询Teacher，但实际行为为Student，Teacher动作概率为0。imitation-final=0且g=0时不查询Teacher。
6. 纯Actor评估中以“构造Teacher/运行Teacher搜索即报错”测试桩验证，确认不调用Teacher，评估前后参数不变。
7. 低层Actor/Critic/Fuzzy/HyperFusion全部requires_grad=False，更新前后权重逐项相同。Sim2D、ROS和原低层eval源码逐字节保持；高层网络/Teacher/安全空间AST对照保持。
8. 3966维、B=1/64、地图/雷达/坐标、方向接缝、半径范围、同方向缩短和无效提案终止等既有检查通过。
9. Replay紧凑存储、独立快照、示范混合采样、保存恢复和原始/实际动作语义保持。
10. imitation-final负数、超过初始系数或NaN在入口拒绝。新版拒绝旧高层，不混用旧Replay。
11. Matplotlib Agg离屏窗口与关闭后继续运行通过。

## 小预算真实流程

均运行于临时目录，没有启动完整训练或长评估，没有使用模拟成功率切换训练阶段。

- 20次交互、前5次Ideal BC、其后15次PPO，退火7次。Ideal数据在切换时清空，最终Replay15条、Critic更新14次、纯BC更新3次。前期没有Critic损失；TensorBoard确认后期RL和BC目标均非零。
- 第12次起g=0，Teacher实际动作概率为0，但因残余BC仍查询教师标签。PPO实际执行全部后期transition。
- 20→22恢复保留ppo阶段、Actor/目标/优化器/Replay及随机状态，Replay累计17条，未再次清空，基线不重复评估。
- 边界专项使用真实开放场景执行3个0.6 m Ideal子目标，第3次仍未结束导航回合：trace记录phase_switch，episode计数为0。边界checkpoint为stage=ppo、Replay为空、Critic更新0、BC更新2，目标Actor与Actor相同。
- 从该边界checkpoint恢复到5次，新增2个真实PPO transition，Replay为2、Critic更新1，BC更新计数保持2；没有重复执行Ideal或清空新数据。
- 无引导8决策流程中，8次训练均实际调用原冻结PPO，另1次独立PPO评估；Teacher构造设为调用即报错，流程通过。低层只加载一次，四模块权重不变。
- 五场景分别完成Ideal及冻结PPO短交互；54决策流程检查确定性Student采样按每10个新回合一组分配、覆盖全部五场景。
- 6→8恢复流程验证阶段后的Replay计数、周期横轴、先保存再评估与最终节点去重。

这些流程的评估时限刻意缩短，不是导航成功率证据。边界专项只限制独立评估环境时长，真实训练仍完成3段运动，评估结果未伪造。

## 未验证和性能限制

- 当前工具环境无CUDA，未运行CUDA、在线Gazebo或真实Tk。本轮为CPU Sim2D和原真实冻结PPO验证。
- 没有自动运行20万次训练、长验证或独立100任务实验，不能宣称已达到90%或稳定100%。
- 未重复2000次固定样本拟合。imitation_result.json仍是v3历史数据：均值0.12107 m、95分位0.32292 m、安全原始提案53/64；网络和原始BC定义未改，不把历史拟合当作新导航成绩。
- Huber和残余BC不保证Q估值正确，也不保证超过次优Teacher。保留0.2 m建图、Teacher弃权、严格无效提案终止及低层执行误差等限制。
- PPO阶段全部真实低层执行会增加训练耗时；这用于对齐最终部署目标，日志保留Ideal/PPO决策数、等效控制步和壁钟时间。
- 完整训练后应检查最终多个checkpoint的成功率、无效提案、超时与SPL，再做独立任务评估；只取得一个最佳checkpoint不能证明最终稳定。last.pt仍只代表最终模型，模型选择沿用现有CSV。
