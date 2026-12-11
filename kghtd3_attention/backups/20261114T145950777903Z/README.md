# Frontier知识引导TD3 v4：示范、衰减模仿与自主强化

高层用TD3选择3.5 m内的连续子目标；低层使用原 `../kghppo_attention_v5/runs/attention_paper/step_180000.pt`，Actor、Critic、Fuzzy、HyperFusion全部冻结，确定性输出速度。高层训练以Ideal为主，5000次决策后每10个新回合安排1个冻结PPO采样回合；每10000次决策保存后，在独立Sim2D环境评估20回合Actor＋PPO。不启动Gazebo、不把评估交互计入20万训练决策。

核心始终是两条知识引导路径：Frontier/Dijkstra Teacher提供训练动作示范，Actor通过模仿损失吸收选点经验，再逐步使用环境奖励自主改进。v4删除阻止强化阶段启动的能力门槛，用固定曲线退出示范与模仿；PPO采样仅用于执行器数据对齐，不增加知识网络或控制器。3966维状态、网络、Teacher、低层、奖励、场景、物理和安全规则保持v3。

## 启动

```bash
cd /home/hnu/turtlebot3_ws/src/paper_7/kghtd3_attention

# 从头训练；本轮需要重新训练高层
python main.py --device cuda --render off
# 可选显示
python main.py --device cuda --render on
# 无引导对照
python main.py --device cuda --guidance off
# 恢复本轮v4，预算不归零
python main.py --device cuda --checkpoint runs/frontier_td3_v4_<UTC>/last.pt
# 纯Actor＋冻结PPO，默认20个验证任务
python main.py --mode eval --device cuda --checkpoint runs/frontier_td3_v4_<UTC>/last.pt
# 同100个独立任务，Actor/Teacher与Ideal/PPO分别报告
python main.py --mode eval --device cuda --checkpoint runs/frontier_td3_v4_<UTC>/last.pt \
  --eval-policy both --eval-executor both --eval-suite test --trace on
# 独立Teacher诊断，不需要高层模型
python main.py --mode eval --eval-policy teacher --eval-executor ppo --device cuda
```

需要NumPy、PyTorch、TensorBoard，窗口需要Matplotlib/Tk。Gazebo手动评估使用 `--backend gazebo --eval-executor ppo --start X Y --goal X Y --yaw DEG`，机器人/雷达参数由 `robot_profile.json` 一次性检查；地图覆盖必须位于 `[-6,6)²`。

新checkpoint为 `FRONTIER_TD3 version4`，不加载旧高层或Replay。旧源码备份在 `backups/20261113T163639704600Z/`，旧runs仍在原位置；可从备份目录运行旧入口并显式指定 `--low-checkpoint` 和旧模型绝对路径。原低层PPO checkpoint格式不变。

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
L_actor = (1-g)*L_RL + 0.5*g*L_BC
```

初期g=1时Actor只模仿，不访问Actor RL分支；batch无标签时跳过Actor优化，Critic及目标更新节奏保持。TD3仍使用双Critic最小目标、每两次Critic更新一次Actor和目标、tau=0.005、学习率1e-4、batch64/warmup256、梯度上限0.5。

独立Teacher＋PPO基线在新训练开始时测一次，Teacher无标签算teacher_abstain失败，不回退Actor。恢复时复用基线。

引导按动作前已完成高层决策数n计算，评估成绩不影响曲线：

```text
g(n) = 1                         n < 50000
       (120000-n)/70000           50000 <= n < 120000
       0                         n >= 120000
Teacher动作概率 = g               普通回合，且标签有效
模仿系数 = 0.5*g
强化权重 = 1-g
```

| 决策数n | Teacher概率 | 模仿系数 | 强化权重 |
|---:|---:|---:|---:|
| 0～50000 | 1 | 0.5 | 0 |
| 85000 | 0.5 | 0.25 | 0.5 |
| 120000及以后 | 0 | 0 | 1 |

- 参数为 `--teacher-demo-decisions 50000`、`--guidance-decay-decisions 70000`、`--imitation-initial 0.5`。同一次采样和随后更新使用相同的动作前计数n，恢复后不归零。
- 初期Actor只模仿，Critic照常学习；50000次起按曲线逐渐引入Actor强化梯度；120000次后停止查询Teacher，历史标签也不计算模仿项。不再存在readiness、连续达标次数或评估控制的退火起点。
- 普通回合：使用 `--high-train-executor ideal`（默认），以概率g执行有效Teacher推荐，无标签时执行Actor；Actor分支带原探索噪声。
- **PPO采样回合**：5000次后，每10个新回合一组安排1个，执行确定性Actor＋冻结PPO，不被Teacher覆盖动作。g>0时对实际访问状态补教师标签，g=0后只做真实环境强化采样。
- 每组轮换采样槽位，避免与五场景循环锁定。`--student-collection-start 5000`、`--student-collection-interval 10`保留。调度独立于g、贯穿余下训练；按回合分配，不保证正好10%的决策来自PPO。每个回合只选择一次执行器，不在途中切换。
- 两类执行器的真实transition全部计入20万预算，评估不计入；训练PPO与周期评估共用进程内一次加载的冻结低层，评估环境仍独立。`--high-train-executor ppo`可用于全部使用PPO的独立实验。
- `--guidance off`关闭所有Teacher查询、动作示范、模仿和基线评估，从第0步纯强化；保留相同的PPO采样调度，不把执行器差异混入无引导对照。

Replay默认50000条，示范/Student存储分区25%/75%，只保存一次。采样示范比例仍为 `0.25+0.5*g`；PPO采样回合归Student分区，但g>0时的有效标签可以参与模仿。g=0后旧示范仍参与TD，不产生模仿梯度。地图uint8、雷达float32，两端新增雷达约144 MB，总数组约509 MB，不含网络/batch/checkpoint副本。所有状态均为独立快照。

## 日志与检查

保留CSV按PPO联合成功率/SPL排序、任务明细、TensorBoard、仅终端评估汇总。保留半径/方向/Cartesian误差、安全提案率、引导权重及损失，增加Ideal/PPO决策数和PPO决策比例；`--trace on`记录教师建议、实际动作、纠正回合标记及行为概率。Teacher示范成功率只统计完整且全部由Teacher执行的回合。CSV仍按PPO成功率、SPL、决策数排序；`last.pt`只是最终模型，评估最佳策略时使用CSV排名首位的`high_*.pt`，不新增模型选择机制。

```bash
python tests/test_td3.py
python tests/check_imitation.py --steps 2000
```

固定样本拟合脚本保留，默认不在本轮重复运行。`tests/imitation_result.json`是v3历史结果：平均误差0.121 m、95分位0.323 m、原始提案安全53/64，未达到当时拟合验收目标；网络和模仿目标本轮未改，不能把该结果写成新的导航成绩。当前调度、混合执行与小预算验证见 `tests/validation_report.md`。

没有自动启动20万次训练。Ideal指标只检查高层，最终导航应以纯Actor＋冻结PPO联合评估为准；Teacher基线、训练中的示范成功率和固定样本拟合均不能代替该指标。
