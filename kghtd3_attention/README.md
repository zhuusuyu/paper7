# Frontier知识约束TD3 v5：Ideal模仿预训练与PPO强化

高层选择3.5 m内的连续子目标，低层使用原 `../kghppo_attention_v5/runs/attention_paper/step_180000.pt`，Actor/Critic/Fuzzy/HyperFusion全部冻结、确定性输出速度。总预算仍为20万高层决策，每万次保存后在独立Sim2D环境进行20回合纯Actor＋PPO评估；评估不计入训练预算。

v5保留原状态、网络、Teacher、安全检查和奖励，只调整训练方式：**前5万次用Ideal学习Frontier示范，不训练Critic；后15万次全部由冻结PPO执行，进行TD3＋持续弱模仿。**不再把Ideal与PPO的TD目标混在一起；Teacher动作示范最终退出，但模仿系数默认保留0.1。评估与部署始终不调用Teacher。

## 启动

```bash
cd /home/hnu/turtlebot3_ws/src/paper_7/kghtd3_attention

# 从头训练；本轮需要重新训练高层
python main.py --device cuda --render off
# 可选显示
python main.py --device cuda --render on
# 无引导对照
python main.py --device cuda --guidance off
# 恢复本轮v5，预算不归零
python main.py --device cuda --checkpoint runs/frontier_td3_v5_<UTC>/last.pt
# 纯Actor＋冻结PPO，默认20个验证任务
python main.py --mode eval --device cuda --checkpoint runs/frontier_td3_v5_<UTC>/last.pt
# 同100个独立任务，Actor/Teacher与Ideal/PPO分别报告
python main.py --mode eval --device cuda --checkpoint runs/frontier_td3_v5_<UTC>/last.pt \
  --eval-policy both --eval-executor both --eval-suite test --trace on
# 独立Teacher诊断，不需要高层模型
python main.py --mode eval --eval-policy teacher --eval-executor ppo --device cuda
```

需要NumPy、PyTorch、TensorBoard，窗口需要Matplotlib/Tk。Gazebo手动评估使用 `--backend gazebo --eval-executor ppo --start X Y --goal X Y --yaw DEG`，机器人/雷达参数由 `robot_profile.json` 一次性检查；地图覆盖必须位于 `[-6,6)²`。

新checkpoint为 `FRONTIER_TD3 version5`，不加载旧高层或Replay。旧源码备份在 `backups/20261114T145950777903Z/`，旧runs仍在原位置；可从备份目录运行旧入口并显式指定 `--low-checkpoint` 和旧模型绝对路径。原低层PPO checkpoint格式不变。

## 状态和网络

普通高层状态共 **3966维**：

| 字段 | 形状 | 归一化 |
|---|---|---|
| 公开占据图 | int8[60,60]，未知−1/自由0/占用1 | 保留三值 |
| 当前完整LiDAR | float32[360]，米 | 除以3.5 |
| 位姿/最终目标 | [x,y,sin(yaw),cos(yaw),goal_x,goal_y] | 坐标除以6 |

地图为0.2 m/格、行y列x、格心−5.9至5.9，每回合清空，只由实际雷达和自身位姿累计。越界明确报错，不静默裁剪。Teacher、Student、安全层共用当前状态快照，Teacher不再额外接收另一个雷达参数，不读取真值地图、私有log-odds或未来信息。

从已有坐标生成机器人/最终目标两个σ=0.2 m高斯标记，CNN输入为占据图＋两个标记。Replay只存单通道地图。高层删除v、w，避免Ideal恒零速度和PPO非零速度造成输入差异；低层仍使用原真实速度。

Actor及两个Critic分别拥有独立编码器：

```text
地图：3×60×60 → Conv16(k3,s2,p1) →16×30×30 → Conv32(k3,s2,p1)
     →32×15×15 → Conv64(k3,s2,p1) →64×8×8 → AvgPool4×4 →1024→128
雷达：360→64→32，ReLU
位姿/目标：6→32，ReLU
拼接：192维
Actor：192→256→3（半径参数、二维方向向量）
Critic各自：拼接2维Cartesian提案，194→256→256→1
```

卷积及地图FC使用ReLU；Actor末层为线性，半径参数解码时Tanh，方向向量标准化。方向头偏置初始化为(1,0)，没有备用方向。零向量采用标准数值epsilon处理；不自动调用Teacher或转向其他自由点。

## 连续动作与安全

半径仍为：最终目标距离小于0.5 m时最小0.1 m，否则最小0.5 m；最大3.5 m。Actor方向由二维向量归一化获得，避免单一Tanh角度的圆周接缝。实际提案、Critic动作与模仿标签均使用机器人坐标Cartesian值除以3.5。

探索噪声标准差0.1；目标平滑噪声标准差0.1、裁剪0.2。噪声作用于归一化半径和角度，角度周期规整，半径限制在允许区间。

安全层仍使用真实雷达角度、−0.032 m传感器偏置、0.15 m扫掠圆盘和束间安全余量。只沿提案方向缩短，固定12次二分；最小半径仍不可行则记 `invalid_subgoal`，−100并终止、不bootstrap。不会借助Teacher、225点或其他方向兜底。Critic评价原始提案的真实后果，Replay另存实际执行点，两者不混用。

高层奖励保持：

```text
100*成功 −100*碰撞 −0.1*等效低层步数 +5*(前后真值最短距离之差)
```

无效子目标另罚−100。成功要求最终目标距离<0.1 m，碰撞优先。成功/碰撞/无效提案不bootstrap；超时/预算截断保留真实下一状态并bootstrap，折扣为 `0.99^(等效低层步数/25)`。真值距离仅用于奖励/SPL，不提供给策略或Teacher。

## Teacher、模仿和纠正采样

Teacher沿用公开观测图上的Frontier/Dijkstra：安全直达最终目标优先，否则选择已知目标路线或Frontier路线，给出范围内安全且有路径进展的路点。无可靠推荐即弃权，不伪造标签。Teacher用于训练和显式诊断；正式Actor评估从不构造或调用Teacher。

模仿目标只平均有效标签：

```text
L_BC = mean[((r-r_teacher)/3.5)^2 + 1-dot(direction,direction_teacher)]
L_RL = -mean(Q1(s,actor(s))) / max(1, stopgrad(mean(abs(Q1))))
lambda = imitation_final + (imitation_initial-imitation_final)*g
L_actor = (1-g)*L_RL + lambda*L_BC
```

初期Actor只模仿，batch无有效标签时不进行Actor优化。Critic和其优化器在Ideal阶段完全不更新，不生成无意义的Critic损失或Q日志。Replay达到warmup后按原policy_delay进行BC更新，阶段结束时完成一次BC更新（若已正常到期则不重复）。

独立Teacher＋PPO基线在新训练开始时测一次，仅供比较，不参与阶段切换。恢复时复用基线；教师诊断弃权不回退Actor。

### 自动切换执行器

- 默认前50000次为Ideal模仿预训练，后150000次为PPO执行的强化学习。
- 第50000次真实transition先写入旧Replay并完成BC更新，然后清空Replay、同步目标Actor，阶段改为ppo；Critic及其优化器仍是未经Ideal TD更新的初始状态。Actor权重及Adam状态保留。
- 边界不等待回合结束。未结束的Ideal回合截断但不记为超时，不记录其不完整回报；下一训练动作前重置任务和观测地图。最后的next_state仍来自真实执行结果。
- 若边界恰好保存，先完成切换再保存评估。边界checkpoint标明stage=ppo、Replay为空，恢复后不会重复清空。到达总预算不再创建下一回合。
- PPO阶段重新达到warmup256后才更新；每条经验更新一次Critic，每两次Critic更新一次Actor和目标网络，tau=0.005、学习率1e-4、batch64、梯度上限0.5。
- Critic改用SmoothL1(beta=1)，不裁剪Q或TD目标；双Critic最小目标、目标平滑和时长折扣保持原实现。
- 原 `--high-train-executor` 选项删除；执行器由阶段自动决定，不需要手动切换。

### 动作退出与残余模仿

按动作前完成的累计决策数n计算：

```text
g(n) = 1                         n < 50000
       (120000-n)/70000           50000 <= n < 120000
       0                         n >= 120000
普通回合Teacher动作概率 = g       只在推荐有效时
lambda(n) = 0.1 + 0.4*g(n)
强化权重 = 1-g(n)
```

| 决策数n | 执行器 | Teacher概率 | 模仿系数 | 强化权重 |
|---:|---|---:|---:|---:|
| 0～49999 | Ideal | 1 | 0.5 | 0 |
| 50000 | PPO | 1 | 0.5 | 0 |
| 85000 | PPO | 0.5 | 0.3 | 0.5 |
| 120000及以后 | PPO | 0 | 0.1 | 1 |

参数：`--teacher-demo-decisions 50000`、`--guidance-decay-decisions 70000`、`--imitation-initial 0.5`、新增 `--imitation-final 0.1`。入口要求 `0 <= imitation-final <= imitation-initial`。同一次采样和更新使用同一个n，恢复不归零。

- 12万次后Teacher不接管动作，但训练仍查询Teacher为真实访问状态提供标签；无有效标签仅计算强化项。后期phase标为regularized_rl，不称为纯RL。
- `--imitation-final 0`可作完全退出消融，g归零后不再查询Teacher或读取历史标签计算模仿。
- 保留已有10%确定性Student纠正回合调度：5000次后每10个新回合一组安排一个，轮换槽位覆盖五场景；这类回合不执行Teacher动作，但仍保留有效标签。其执行器与当前阶段一致：前期Ideal、后期PPO，不再混合两种TD动力学。
- `--student-collection-start`、`--student-collection-interval`继续有效。分配按回合而非决策，比例日志记录实际值。
- `--guidance off`跳过Ideal模仿，直接从第0次在PPO环境做纯TD3；Teacher、BC和基线评估全部关闭。

Replay默认50000条，示范/Student存储分区25%/75%，只保存一次。采样示范比例仍为 `0.25+0.5*g`；确定性Student纠正回合归Student分区。Ideal数据在切换时清空，后期全部来自PPO；g=0后有效教师标签仍可产生弱模仿梯度，示范经验仍可参与TD。地图uint8、雷达float32，两端新增雷达约144 MB，总数组约509 MB，不含网络/batch/checkpoint副本。所有状态均为独立快照。

## 日志与检查

保留CSV按PPO联合成功率/SPL排序、任务明细、TensorBoard、仅终端评估汇总。保留半径/方向/Cartesian误差、安全提案率、引导权重、损失和Ideal/PPO决策数，新增imitation_updates、stage及终止样本Q误差/无效动作正Q比例；`--trace on`记录教师建议、实际动作、纠正回合标记及行为概率。Teacher示范成功率只统计完整且全部由Teacher执行的回合。CSV仍按PPO成功率、SPL、决策数排序；`last.pt`只是最终模型，评估最佳策略时使用CSV排名首位的`high_*.pt`，不新增模型选择机制。

```bash
python tests/test_td3.py
python tests/check_imitation.py --steps 2000
```

固定样本拟合脚本保留，默认不在本轮重复运行。`tests/imitation_result.json`是v3历史结果：平均误差0.121 m、95分位0.323 m、原始提案安全53/64，未达到当时拟合验收目标；网络和原始BC定义未改，不能把该结果写成新的导航成绩。当前两阶段调度、残余模仿与小预算验证见 `tests/validation_report.md`。

没有自动启动20万次训练。Ideal指标只检查高层，最终导航应以纯Actor＋冻结PPO联合评估为准；Teacher基线、训练中的示范成功率和固定样本拟合均不能代替该指标。
