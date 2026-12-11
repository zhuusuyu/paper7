# V5 version3：动作与模仿共享退火验证

日期：2026-11-11。仅修改引导调度、计数衔接、CLI/模型版本、日志和相应测试；网络、低层、执行器、Teacher规划、Replay、奖励及Mask未改。

## 本轮实际验证

- `tests/test_frontier_ddqn.py`：**34项通过，约6.3秒**，包含此前的数值、几何、两种执行器及低层冻结回归。
- 检查n=0、49999、50000、85000、119999、120000、200000；g在5万处连续，8.5万为0.5，12万及以后为0；λ始终为lambda_initial×g，与warmup无关。
- mock四次梯度更新，确认同一组在n=85000全部使用λ=0.25。
- g归零后用“Teacher/CE调用即报错”桩验证：不再查询标签、不计算模仿；历史示范数量不变，TD仍能改变Student参数。
- Teacher无标签时Student安全回退，trace记录teacher_fallback，训练计数记录teacher_fallbacks。
- 默认总预算200000；实际运行仅使用缩小预算，没有启动20万次训练。

## 20次决策入口检查

产物均在 `/tmp/frontier_shared_*`，未覆盖原runs。

参数：总20决策、示范边界5、退出边界12、warmup2、batch2、每条经验4次更新、每10次保存评估，验证1回合且回合超时20个等效控制步。

1. 严格采集20条transition并保存version3；Teacher有效时初期全部执行教师动作。
2. 逐行核对trace：n<5时g=1，之后g=(12−n)/7；p=g、λ=0.5g。n≥12时Teacher查询为False，行为来源全部Student。
3. 读取TensorBoard，核对每组四次更新平均的weighted_teacher=0.5×g×teacher，与同一次采样的曲线一致，没有加一错位。
4. 从high_000010.pt恢复至20：第一条新动作编号11，g=2/7；沿用保存的5/12边界，没有恢复成新默认5万/12万或重新归零。
5. 从20切换PPO适配至22，显式开启guidance以检查时钟：stage_decisions为2，但g仍为0、λ为0且没有Teacher调用；证明确实读取累计高层决策而非阶段计数。
6. 实际version2 checkpoint完成短Student评估；尝试续训在采样前以明确错误拒绝。旧模型和记录不修改，不迁移Replay。
7. `git diff --check`和实现文件语法检查通过。

所有短评估均因刻意设置极短回合而超时，不代表导航性能。测试使用CPU；未启动长训练或新增CUDA/Gazebo联调。以下保留上一轮version2验证记录供追溯，其中旧调度仅代表历史实现。

---

# 历史：V5 version2重构验证（上一轮）

日期：2026-11-11。环境Python：`/home/hnu/anaconda3/envs/turtlebot3_ws/bin/python`。

## 已完成的测试

`python tests/test_frontier_ddqn.py`：**32项通过，完整运行约6.1秒**。

- 原3610维状态、占据图坐标/seen/三值编码、CNN B=1/64前后向、全部225个优势均值、Masked CE、Frontier/Dijkstra及路径进展测试保留并通过。
- Ideal无障碍到点、转向/时间/路程、零运动、最终目标途中到达、圆角碰撞、墙体/U型墙/窄缝连续碰撞、碰撞后不观测、转向/平移中途超时通过。
- 物理膨胀精确使用圆角，不以方形膨胀代替；线段首次碰撞计算能检查两次雷达采样之间的障碍。
- 沿实际路径采集多帧LiDAR、公开观测图新增空间、Teacher和Student共享状态通过。
- Teacher执行调度、无标签使用Student、实际执行动作/来源与Replay一致、独立λ与ε、无引导完全关闭Teacher通过。
- 示范/Student分区容量、25%采样、样本不足补齐、无重复采样、统一环形池来源计数、uint8地图快照与恢复通过。
- 浮点 `gamma^(k_equiv/25)`、在线选/目标估值、终止不bootstrap、截断bootstrap、全False下一Mask通过。
- 目标网络同步、完整checkpoint恢复、适配清空Replay但保留网络通过。
- Ideal模式对低层PPO构造/torch.load使用“调用即报错”测试桩，实际交互通过。
- 五种原始场景分别完成Ideal及冻结PPO短交互，低层Actor/Critic/FuzzyKnowledge/HyperFusion在高层更新前后逐项相同且requires_grad=False。
- 两种纯Student评估使用“Teacher构造/搜索调用即报错”桩，均通过；评估不改变训练环境位置、地图或全局NumPy随机状态。
- 无安全动作独立终止、−100、不bootstrap，初始化空Mask报错通过。
- 原Student网络、Teacher逻辑、SubgoalSpace、SubgoalProgress以及低层类/GAE/观测函数AST未改变；原 `eval.py`、ROS文件逐字节未改。
- Matplotlib Agg离屏渲染、关闭后不影响执行通过，未出现原图例警告。未验证桌面Tk交互。

## 实际入口smoke

产物均在 `/tmp/frontier_fast_*`，没有写入或覆盖原训练runs。

### 1. 三阶段采集与低层解耦

12个高层决策、每6个保存/Ideal评估一次、warmup2、batch2、每条经验更新1次、同步间隔2、示范边界2/6、λ衰减6决策、回合超时20个等效控制步。

显式传入不存在的 `--low-checkpoint /tmp/no_low_model_exists.pt`，训练与周期评估正常完成，证明不依赖低层模型文件。

- 高层决策=transition=12，实际Teacher执行3次、Student9次，Replay12条，更新11次。
- 行为概率 `[1,1,0.8,0.6,0.4,0.2,0,…]`；λ `[0.5,0.5,0.5,0.4167,0.3333,0.25,0.1667,0.0833,0,…]`。
- 监督比行为执行晚退出；两者都归零后停止查询Teacher。
- 保存high_000006/high_000012/last，CSV两行；版本2，不含low_checkpoint权重。
- 累计等效低层步数240，与12个高层决策分开。
- 该次CPU短参数运行采样约0.55秒、更新约0.20秒、训练约1.52秒、评估约0.20秒、总约1.75秒。batch仅2，**不是默认batch64的吞吐结论，也不能据此推断完整训练加速倍数**。

### 2. 完整恢复

从上述12决策恢复至14：Replay14条、更新13次、调度未重置，保存一次本次最终模型。总预算未归零。

### 3. PPO适配

同一12决策checkpoint切换PPO，训练至14：stage_origin=12、stage_decisions=2，Replay仅2条新PPO经验。Teacher执行概率和λ均为0，未生成教师标签，高层优化器/网络和全局更新计数保留。

### 4. 配对纯Student评估

同一checkpoint，Ideal和PPO均使用seed5000000、超时4控制步。两种trace均为teacher_queried=False、behavior_source=student。任务/汇总CSV明确标出执行器、ideal_success_rate及ppo_integrated_success_rate；独立TensorBoard同时含eval/ideal_success_rate与eval/ppo_success_rate。

本次两种结果均超时。如此短的回合只检查接口，不是导航性能比较。

### 5. 无知识消融

4决策流程，Teacher查询/执行为0，更新3次，使用普通全容量环形Replay，保存/Ideal评估完成。

### 6. 预算截断与未完成回合

另运行2个决策、默认160秒回合预算：累计约148.98等效控制步，未结束完整导航回合，episodes=0；最后transition为truncated=True、terminated=False，trace原因为training_budget，保留真实下一状态和bootstrap。

### 7. 保存与日志

检查CSV行数等于本次成功保存的high模型数量，没有last重复行；读取TensorBoard事件核对TD/CE、三个独立调度、行为/Replay来源及两种评估。检查时间文件包含累计及本次运行的采样/更新/评估耗时。

## 建图量化与尚未验证的内容

- `mapping_results.json`保留上一版的24条观测地图量化测量；OnlineOccupancyMap及Teacher规划逻辑未修改。原测量显示0.3 m直通道会受0/0.1 m对齐影响，不能宣称0.2 m地图无损保留所有窄通道。原五场景几何没有改变。
- Ideal保留物理碰撞与带噪LiDAR，但采用旋转后直线移动、结束速度零、较稀疏沿途观测。PPO可能出现转弯、停滞、非零速度及不同地图证据分布；这种执行差距没有由smoke验证消除。
- 当前测试环境CUDA不可用，实际流程仅CPU；未做CUDA、真实Tk或Gazebo在线联调。
- Gazebo没有真值距离场，因此其真实最短路径距离/SPL留空，不伪造数值。
- 未自动运行10000/100000决策训练、长期联合评估或成功率实验。Teacher真实质量、Ideal收敛和PPO联合导航成功率都需要后续完整运行。
- `legacy_frontier_v1/`的源码备份hash均验证，旧入口 `--help`可运行；原运行记录通过runs链接复用，没有删除或改写。
