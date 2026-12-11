# V5：理想执行器快速训练＋教师示范＋DDQN

高层使用共享在线观测图的 CNN＋MLP＋Dueling Double DQN。训练默认用几何安全的 IdealSubgoalExecutor，每个选点产生一条高层经验；Teacher早期可以实际执行动作，并通过CE辅助学习。正式评估始终是纯Student，可分别选择Ideal或冻结PPO执行器。

低层PPO-Attention的网络、模糊知识、超网络、364维观测和权重不改。**Ideal成绩不是最终机器人导航成绩，必须用冻结PPO联合评估检验执行差距。**

## 运行

依赖 NumPy、PyTorch、TensorBoard；窗口另需Matplotlib/Tk，Gazebo需要原ROS1依赖。训练在本目录运行：

```bash
cd /home/hnu/turtlebot3_ws/src/paper_7/kghppo_attention_v5

# 建议先手动检查10000个高层决策；默认总预算为200000；这10000次仍处于Teacher示范期
python main.py --device cuda --high-train-executor ideal --guidance on \
  --max-high-decisions 10000 --render on

# 完整预算；不读取或依赖低层checkpoint
python main.py --device cuda --high-train-executor ideal --guidance on \
  --max-high-decisions 200000 --teacher-demo-decisions 50000 --teacher-mixed-end 120000 \
  --lambda-initial 0.5 --render off

# 无知识消融：相同状态、网络、候选和DDQN更新，无Teacher/示范/监督
python main.py --device cuda --high-train-executor ideal --guidance off \
  --max-high-decisions 200000 --render off

# 仅恢复新版version3，同执行器总决策预算继续累计
python main.py --device cuda --checkpoint runs/frontier_fast_<时间>/last.pt \
  --max-high-decisions 200000

# 纯Student Ideal评估：test固定100任务，五类各20个
python main.py --mode eval --device cuda --checkpoint runs/frontier_fast_<时间>/last.pt \
  --eval-executor ideal --eval-suite test

# 同一个Student配对评估，Ideal和冻结PPO使用相同任务seed
python main.py --mode eval --device cuda --checkpoint runs/frontier_fast_<时间>/last.pt \
  --eval-executor both --eval-suite test \
  --low-checkpoint runs/attention_paper/step_180000.pt --trace on

# 只评估冻结PPO联合导航
python main.py --mode eval --device cuda --checkpoint runs/frontier_fast_<时间>/last.pt \
  --eval-executor ppo --eval-suite test --render on

# 可选PPO适配：累计200000 -> 220000决策，只更新高层
python main.py --device cuda --high-train-executor ppo \
  --checkpoint runs/frontier_fast_<时间>/last.pt --max-high-decisions 220000 \
  --low-checkpoint runs/attention_paper/step_180000.pt --guidance off
```

同执行器恢复需维持seed、scenario和timeout；学习配置从checkpoint恢复。恢复PPO适配仍需传 `--high-train-executor ppo`。Ideal→PPO适配保留网络、目标网络、优化器及全局计数，清空旧Replay并从新回合开始；默认教师执行和监督为0，ε按新阶段重新退火。显式 `--guidance on` 时，引导仍按累计高层决策计算，不按新阶段重启；超过120000次仍为零。

`--eval-episodes` 默认20；`--eval-suite test` 固定100。周期评估固定为Ideal纯Student，默认每2000个高层决策执行，训练时不加载PPO。手动 `--eval-executor both` 才执行两种联合比较。评估不消耗训练决策预算。

保留独立教师诊断：

```bash
python main.py --mode eval --eval-policy teacher --eval-executor ideal \
  --eval-episodes 20 --device cuda --trace on
```

教师诊断无标签时记 `teacher_abstain`，不回退Student，不进入Student排名。

## 网络、状态与在线信息边界

原状态和网络不变：

| 输入 | 形状与含义 |
|---|---|
| 在线占据图 | int8[60,60]；未知−1、自由0、占用1 |
| 机器人状态 | float32[10]：x、y、sin(yaw)、cos(yaw)、goal_x、goal_y、v、w、精确终点槽位/224、有效标记 |
| 安全Mask | bool[225]，单独提供 |

普通状态共3610维。地图0.2 m/格，覆盖 `[-6,6)²`，行y、列x，格心−5.9到5.9；位置除以6、速度除以原上限。

CNN：`1×60×60 → Conv16(k3,s2,p1) →16×30×30 → Conv32 →32×15×15 → Conv64 →64×8×8 → AdaptiveAvgPool4×4 →1024→128`；状态MLP `10→32`。拼接160维后并行 `Value:160→128→1`、`Advantage:160→128→225`，隐藏层ReLU，`Q=V+A−mean(A)`，对全部225优势取均值。

候选保持15个半径中心 `(i+0.5)×3.5/15`、15个方向 `j×24°`，索引 `i×15+j`；普通候选严格大于0.5 m。原完整扫掠0.15 m圆盘Mask、雷达可见性、传感器偏置及精确终点替换均保留，槽位标记公开给Student。

`robot_profile.json` 是独立参数来源，由原低层配置提取：v_max=0.2、w_max=1.5、action_duration=0.2、360束真实角度、最大量程3.5、雷达后置0.032、物理半径0.105。Ideal只读该JSON；PPO加载时一次性核对传感器/速度配置，避免隐式改变归一化。

地图只融合实际位置的LiDAR：自由−0.4、命中+0.85、证据限制±4，seen独立保存，同帧同格唯一更新、命中优先。Teacher只读公开三值图、机器人状态、同一次候选坐标和Mask。内部log-odds、真值墙体、真值距离场均不提供给策略。越界明确报错，不裁剪历史。

## Ideal执行与物理时间

1. 高层从有效候选中选一个世界坐标子目标。
2. 先原地转向，再直线平移。参考速度默认0.15 m/s，角速度1 rad/s，分别用 `--ideal-v-reference`、`--ideal-w-reference` 配置，不超过原上限。
3. 圆形机器人与墙体的连续碰撞：将每个矩形墙膨胀0.105 m，精确分解为两条矩形带及四个圆角，计算线段首次相交位置。碰撞前1微米停下，标记collision，不穿墙。真值几何仅在环境执行、雷达和奖励中使用。
4. 转向后观测一次；沿实际平移每0.2 m及最终停止点调用原360束带噪雷达，更新累计地图。`--ideal-observation-interval`可调整。没有执行的路段、碰撞之后不产生观测。
5. 正常结束朝向运动方向、速度置零；极短/零位移保持原朝向。途中进入最终目标0.1 m区域即结束。
6. `duration=实际转向耗时+实际移动耗时`，`equivalent_low_steps=duration/action_duration` 保留浮点数。回合时间预算仍为 `timeout_steps×action_duration`，默认160 s。超时中断当前转向或移动，不先到子目标再补记超时。

Ideal每次选点完成一条transition，沿途观测不增加决策。PPO模式保留原多步控制、到点/停滞/自适应时限/终点可见事件换点，等效低层步数取真实控制步数。两者共用状态编码、候选及观测地图，但运动和观测频率有实际差异；trace记录前后v/w，不能把Ideal成功率当成PPO执行能力。

## Teacher行为与学习

Teacher逻辑保持原样：有效精确终点优先；否则在公开已知自由图上八邻接Dijkstra，禁止穿未知及斜角；最终目标已知可达时参考目标，否则按 `已知路径距离+到终点欧氏距离−信息收益` 从全部可达Frontier选参考。由候选路径进展减路径偏差选出安全标签，无可靠推荐时弃权。规划只用于标签及训练显示。

动作与模仿共用同一线性因子，n为本次动作前已完成的**累计高层决策数**，不含评估：

```text
g(n) = 1                             n < 50000
       (120000 - n) / 70000           50000 <= n < 120000
       0                             n >= 120000

p_teacher = g(n)
lambda = lambda_initial * g(n)        lambda_initial默认0.5
```

| 累计决策数n | Teacher执行概率 | 模仿系数 |
|---:|---:|---:|
| 0～50000 | 1 | 0.5 |
| 85000 | 0.5 | 0.25 |
| 120000及以后 | 0 | 0 |

5万处连续衔接，不再突然降到80%。配置为 `--teacher-demo-decisions 50000`、`--teacher-mixed-end 120000`、`--lambda-initial 0.5`。独立模仿退火和固定Teacher概率参数已删除，避免绕过同步退出。

同一次采样及随后四次更新共用动作前的n，不在采样后加一错开曲线。warmup只控制何时开始优化，不影响g。Student ε仍独立：warmup内0.3，之后2000个阶段决策降至0.02；切换执行器可重启ε，但不能重启g。

前5万次Teacher有效时全部采用教师动作；无标签时用安全Student动作，并记录回退次数。混合期以g为概率选择Teacher。Replay的action永远是**实际执行动作**。12万次以后不再查询Teacher，不再采用Teacher动作，Replay中的历史标签也不产生CE梯度；历史示范仍可用于TD学习，不清空Replay。

普通评估从第一回合开始就是纯Student，与训练引导阶段无关。`--guidance off`同时关闭Teacher动作和模仿监督。

损失仍是Huber Double DQN＋λ×有效标签Masked CE。CE默认有效Q标准化，标准差停止梯度并下限1，温度默认1；无标签batch返回有限零。TD下一动作由在线Student选、目标Student估值，折扣为 `gamma^(equivalent_low_steps/25)`。每条经验默认4次更新，每200组学习同步目标网络。

奖励保持 `100*成功−100*碰撞−0.1*等效步数+5*真值最短距离改善`。没有新增Frontier/一致性/新颖度奖励。无安全动作独立记 `no_safe_action`、附加−100并不bootstrap，初始化空Mask明确报错。成功、碰撞不bootstrap；超时和训练预算末尾截断保留真实下一状态及bootstrap。

## Replay、保存和日志

Replay容量默认50000，两端地图uint8、状态float32、Mask bool、动作/标签int16；新增行为来源uint8、duration及等效步数float32，不保存路径或距离场。

默认 `--demo-replay-ratio 0.25`：同一套数组分成12500示范槽和37500Student槽，各自环形写入，不重复存储。batch64优先16条示范，缺额从其他可用样本补齐，不重复采样。比例0使用统一普通环形池；无引导消融自动使用全容量普通池。CE依据teacher_valid，不依据行为来源。

新版 `FRONTIER_DDQN` version3保存网络、目标、优化器、有效Replay、全局/阶段计数、调度、配置、机器人参数及随机数状态，**不嵌入低层权重**。每2000个决策保存 `high_*.pt` 后评估，正常结束保存 `last.pt`，节点重合不重复。version3恢复不重置总预算或共享曲线，从新回合开始。本方案从头训练高层，现有version2仅允许评估，不隐式续训；网络、输入和低层加载不变。

训练目录 `runs/frontier_fast_<UTC>/`：

- checkpoint_metrics.csv按Ideal纯Student成功率、SPL、累计决策数排序，明确 `selection_metric=ideal`；PPO列留空，不伪造联合成绩。
- ideal_tasks_high_*.csv保留每任务结果；validation seeds从5000000开始，test从7000000开始。
- trace用 `--trace on` 开启，保存Teacher推荐、Student动作、实际动作、行为来源、共享g、动作概率/模仿系数、独立ε、回退标记、前后位姿/速度、物理时长及奖励。
- TensorBoard记录训练决策/等效步数/时间、行为比例、教师有效率/一致率、共享g与模仿系数/动作概率、独立ε、TD/CE及加权CE、示范池大小、Ideal验证与五类场景结果。
- `train/guidance_factor`记录共享g；`teacher/invalid_fallback_count`记录无有效标签而使用Student的次数。trace的high_decision从1开始，该动作使用的n=high_decision−1。
- `teacher/demo_success_rate`仅统计完整且全部由Teacher执行的回合；混合回合单独计数，不称为纯示范成功率。
- config.json、robot_profile.json、progress.json、timing.json记录配置、计数、采样/更新/评估及总壁钟时间；timing中run_*为本次运行增量，其余计数为checkpoint累计值。

周期评估使用独立且不绘图的Sim2D，不重置训练回合、地图或Replay，训练窗口保留最后一帧。手动Student评估生成单独的任务/汇总CSV和TensorBoard事件，其中Ideal与PPO标签分别为 `eval/ideal_*`、`eval/ppo_*`；汇总明确区分ideal_success_rate和ppo_integrated_success_rate。两种执行器结果不混合排名。

## Gazebo、备份与验证

Gazebo只用冻结PPO执行，通信文件不改：

```bash
python main.py --mode eval --backend gazebo --eval-executor ppo --device cuda \
  --checkpoint runs/frontier_fast_<时间>/last.pt \
  --start -3 1 --yaw 180 --goal -5 -2 --eval-episodes 1
```

固定地图覆盖仍为 `[-6,6)²`，例如目标x=−6.5的House任务不兼容。Gazebo没有真值最短距离场，SPL留空，只报告真实结果与实际路程。原低层 `eval.py` 是原独立低层评估入口，未修改。

- 本次修改前的V5 version1保存在 `legacy_frontier_v1/`，runs链接复用原记录，旧模型用其入口运行。
- 更早的V2高层仍在 `legacy_high/`，没有覆盖旧备份和原实验记录。

```bash
python tests/test_frontier_ddqn.py
python tests/check_mapping.py
```

实际测试记录见 `tests/validation_report.md`。这里只做单元和小预算流程检查，没有自动启动完整训练。Ideal速度状态为零、转向/平移理想化、沿途观测较稀疏，这些与冻结PPO存在执行差距；最终导航能力需手动联合评估，不能由短测试或Ideal成绩推断。
