# V5：Frontier/Dijkstra 路线知识自适应融合 DDQN

高层由原神经 Dueling Double DQN 和一个小型融合门控组成。FrontierTeacher 从**机器人自己观测的地图**产生225个候选的路线评分，知识参与训练与评估选点。默认 `adaptive + teacher-rollout on + teacher-ce off`，损失仅为融合Q上的TD损失。

低层 PPO-Attention、Ideal执行器、PPO执行方式、场景、225动作、安全Mask和奖励保持原实现。训练执行仍使用Ideal；周期评估改用原先训练好的冻结PPO低层。进程启动时加载一次`runs/attention_paper/step_180000.pt`，四个低层模块全部冻结，仅用于PPO执行，不参与Ideal训练动作生成。**Ideal结果只反映高层与理想执行器，不能代替冻结PPO的联合导航结果。**

## 运行

依赖 NumPy、PyTorch、TensorBoard；窗口另需Matplotlib/Tk，Gazebo需要原ROS1依赖。

```bash
cd /home/hnu/turtlebot3_ws/src/paper_7/kghppo_attention_v5

# 主方法：20万次高层决策，Ideal训练；每10000决策保存后用冻结PPO评估20回合
python main.py --device cuda --render off

# 固定融合：alpha=0.4；仍默认开启早期Teacher示范，关闭CE
python main.py --device cuda --fusion-mode fixed

# 自适应融合，但不让Teacher覆盖动作：可单独检验融合的作用
python main.py --device cuda --fusion-mode adaptive --teacher-rollout off

# 真正无知识基线：不实例化或调用规划器，无示范、无CE、无融合
python main.py --device cuda --fusion-mode none

# 可选：无融合、有监督；这是独立消融，不是纯DDQN基线
python main.py --device cuda --fusion-mode none --teacher-rollout on --teacher-ce on

# 可选：主方法额外加入原神经分支CE监督
python main.py --device cuda --teacher-ce on

# 完整恢复v4，总决策预算继续累计，保存的融合配置自动恢复
python main.py --device cuda --checkpoint runs/frontier_fast_<时间>/last.pt

# 默认PPO联合评估：自动使用checkpoint的融合模式；test为固定100任务
python main.py --mode eval --device cuda --checkpoint runs/frontier_fast_<时间>/last.pt \
  --eval-executor ppo --eval-suite test

# 相同任务的Ideal / 冻结PPO配对评估
python main.py --mode eval --device cuda --checkpoint runs/frontier_fast_<时间>/last.pt \
  --eval-executor both --eval-suite test --trace on \
  --low-checkpoint runs/attention_paper/step_180000.pt

# 显式从旧FRONTIER_DDQN version3初始化神经online；不是恢复训练
python main.py --device cuda --init-high-from-v3 runs/<旧实验>/high_050000.pt
```

不自动选取旧模型；已发散模型不适合作为默认初始化。`--init-high-from-v3`只迁移神经online权重，门控零初始化，Target重新同步；优化器、Replay和计数全新。终端明确打印迁移结果。它不能与`--checkpoint`或评估模式组合。

三个独立开关：`--fusion-mode none/fixed/adaptive`、`--teacher-rollout on/off`、`--teacher-ce on/off`。none默认关闭后二者，但允许显式开启监督实验。旧`--guidance on`等价于`adaptive/on/off`，`--guidance off`等价于`none/off/off`；旧别名与三个新开关同时显式出现时报错。

手动评估的`--eval-executor`默认也是`ppo`，可显式选择`ideal`或`both`进行对照；训练期间的周期评估固定用PPO。`--low-checkpoint`可指定原训练好的低层模型，缺失或不兼容会在加载边界报错。

正式评估始终ε=0、Teacher动作覆盖概率=0。**fixed/adaptive评估仍运行Frontier/Dijkstra及融合；只有none且关闭监督的基线才是不使用知识控制器的方法。**`--eval-policy student`沿用原参数名，这里表示没有Teacher强制覆盖动作，并不表示关闭融合。缺少必要知识控制器会报错；规划正常弃权才允许精确退回神经Q。

同执行器恢复需维持seed、scenario和timeout；学习及融合配置从checkpoint恢复，不允许通过恢复入口偷偷更换融合模式或示范/CE设置。周期验证使用独立Sim2D环境和冻结PPO，默认20回合，不启动Gazebo，不打断Ideal训练回合，不污染地图、Replay或训练随机序列。评估交互不计入20万训练决策。保存与评估间隔由`--eval-interval-high`控制，默认10000；正常结束额外保存评估一次，与周期节点重合则不重复。默认20万预算共20次周期评估。现有v4模型可以恢复，默认采用新的评估间隔和PPO执行器，无需转换模型。

## 状态、网络与动作

| 输入 | 形状与内容 |
|---|---|
| 在线占据图 | int8[60,60]，未知−1、自由0、占用1 |
| 机器人状态 | float32[10]：x,y,sin(yaw),cos(yaw),goal_x,goal_y,v,w,精确终点槽位/224,有效标记 |
| 安全Mask | bool[225]，另行提供 |

普通状态共3610维。地图0.2 m/格，覆盖`[-6,6)²`，行y列x；格心−5.9到5.9。位置除以6，速度除以原上限；实际观测或任务越界明确报错，不裁剪历史。

神经网络不变：

- CNN：`1×60×60 → Conv16(k3,s2,p1) →16×30×30 → Conv32 →32×15×15 → Conv64 →64×8×8 → AdaptiveAvgPool4×4 →1024→128`，ReLU。
- 状态MLP：`10→32`，ReLU。
- 拼接160维，Value：`160→128→1`，Advantage：`160→128→225`；`Q_N=V+A−mean(A)`，原优势均值仍覆盖全部225动作。
- 仅adaptive增加门控：`13→32→1`，ReLU/Sigmoid；最后线性层权重、偏置初始化为0。

候选保持15个半径中心`(i+0.5)×3.5/15`、15个方向`j×24°`，索引`i×15+j`。普通候选严格大于0.5 m；保留完整扫掠0.15 m圆盘Mask、雷达可见性、后置传感器偏置以及动态精确终点替换。替换槽位公开在机器人状态中。

`robot_profile.json`独立保存v_max=0.2、w_max=1.5、action_duration=0.2、原360束真实角度、量程3.5、雷达后置0.032、物理半径0.105。Ideal只读JSON；PPO加载边界核对配置，Actor/Critic/Fuzzy/Hypernetwork全部冻结，不修改低层归一化或确定性推理。

## 一套路线评分与三种有效性

`FrontierTeacher.evaluate(state, world, mask)`只读取公开三值图、机器人状态、同一次候选坐标及Mask。`recommend()`是其兼容包装，不维护第二套规划器，无隐藏参考点记忆。地图由LiDAR/Odometry累计，内部log-odds及仿真真值不提供给Teacher。

1. 精确终点安全直达时，所有安全候选都用几何进展评分：
   `K_i=clip((|R-G|−|p_i-G|)/max(|p_i-R|,1e−6),−1,1)`。Teacher推荐优先精确终点，但不把知识改成one-hot，不对融合Q的几何并列人为指定优先级。
2. 否则，在已知自由图上八邻接Dijkstra，禁止穿未知和斜穿墙角。最终目标已知可达时作为参考；否则从全部可达Frontier按`已知路径距离＋到最终目标的欧氏距离−信息收益`选参考，信息半径1 m。不限制参考Frontier必须在3.5 m内。
3. 反向距离场给出候选到参考点距离。安全、已知自由且连通的候选评分：
   `S_i=D_T(R)−D_T(p_i)−w_deviation×d(p_i,参考路径)`。
   路径偏差为到路径线段的最短距离；评分保持米制，**保留负值，不除以候选距离**。未知或不可达候选route_valid=False，填0。

返回`RouteKnowledge`：scores[225]、route_valid[225]、valid、recommended_action、teacher_action_valid、reason、coverage、score_spread、best_progress、用于显示的view。

- `route_valid`：这个候选评分可靠。
- `valid`：整组知识可用于融合。默认至少两个可靠安全动作、coverage≥0.1、可靠评分标准差≥0.001。
- `teacher_action_valid`：有值得直接示范的动作。普通路线需进展>0.05 m且评分>0，再选最高评分、并列按动作索引；精确终点优先。

融合有效而Teacher无正进展推荐、Teacher能推荐唯一精确终点而整组知识无效，均是正常情况。规划失败弃权，不投影障碍点、不重试、不读取真值补齐。

## 融合与DDQN

神经均值μ_N、标准差σ_N仅统计安全动作。知识均值、标准差仅统计`安全Mask ∩ route_valid`；不可靠动作标准化知识严格置0。

```text
Khat = (K − mean_reliable(K)) / max(std_reliable(K), 0.1)  # 不可靠动作=0
c_N = clamp(stopgrad(std_safe(Q_N)), 1, 10)
Q_M = μ_N + (1−alpha)(Q_N−μ_N) + alpha*c_N*Khat
```

- none：完全返回原Q_N。
- fixed：有效知识时alpha=0.4。
- adaptive：有效知识时alpha=0.8×gate(context)，初始alpha=0.4。
- 知识无效时显式返回原Q_N，逐元素精确相等；不对全False下一Mask运行argmax。

门控13维上下文：归一化机器人10维＋coverage＋`score_spread/(1+score_spread)`＋`σ_N/(1+σ_N)`，全部停止梯度。知识和尺度统计不接收神经梯度；门控通过实际动作的TD损失学习。知识有效时保留安全动作Q均值，知识路线无效的动作仍可由神经分支选中，不额外缩小安全Mask。

ε-greedy的贪心部分选Q_M，随机部分均匀选安全动作。当前TD取真实执行动作的Q_M；Online融合Q选下一动作，Target融合Q估值，使用同一份下一状态知识。目标同步同时复制神经网络和门控。

默认Adam学习率1e−4，每条新经验更新1次，每200个有学习的高层决策同步Target；batch64、warmup256、gamma0.99、梯度上限0.5保持原配置。折扣仍为`gamma^(equivalent_low_steps/25)`。

主方法只计算Huber TD。`--teacher-ce on`时额外对**原神经Q分支**计算Masked CE，不通过CE训练门控；沿用原有效Q标准化（标准差detach，下限1）、温度1、初始系数lambda_initial=0.5。无标签batch知识损失为有限零。

## 示范退出与执行器

预算默认200000次高层transition，评估不占训练预算。n为动作前已完成的累计决策：

```text
g(n) = 1                       n < 50000
       (120000−n)/70000         50000 <= n < 120000
       0                       n >= 120000
p_teacher = g(n)                仅teacher-rollout on
lambda_CE = 0.5*g(n)            仅teacher-ce on
```

Teacher有效时，早期可按p_teacher覆盖ε-greedy动作；无推荐时执行当前融合策略，记录回退。Replay action始终是真实执行动作。示范退出后不覆盖动作、可选CE也退出，但**fixed/adaptive知识控制器仍运行**。none且两个监督开关退出后停止生成标签。同一次采样和更新使用同一动作前n。

Ideal保留先转向、再直线移动，默认0.15 m/s、1 rad/s；圆角几何膨胀0.105 m防止穿墙，沿实际行程每0.2 m及停止点采360束雷达，更新地图。未执行路段不产生观测。duration为转向＋移动时间，equivalent_low_steps=duration/0.2保留浮点。回合预算800×0.2=160 s；中途进入最终目标0.1 m区域即结束。PPO模式继续原到点/停滞/自适应时限/终点可见事件换点。

奖励不变：`100*成功−100*碰撞−0.1*等效步数＋5*真值A*距离改善`。真值距离只作奖励和SPL统计。无安全动作独立记no_safe_action、罚−100且不bootstrap；成功/碰撞优先。超时和训练预算截断保留真实下一状态及bootstrap。

## Replay、恢复和日志

Replay容量50000；地图uint8、状态float32、Mask bool、动作/标签int16。新增两端评分float16、route_valid bool、整组有效标记和三项float32统计，不保存距离场或路径。采集与Replay统一使用**float16→float32后的同一评分**，有效性及评分标准差据此计算。新增知识字段约68.8 MB，完整预分配数组约456.3 MB（十进制，不含模型/优化器/临时batch）。

下一知识在执行后从真实下一观测生成，并作为下一次选点的当前知识复用；reset清缓存。真正终止无需下一知识；截断保留知识用于bootstrap。更新只读Replay，不运行Dijkstra。当前快照缓存不构成隐藏Frontier anchor。

示范开时沿用25%示范分区和混合采样，每条transition仅存一次，缺额从剩余经验补齐，batch内不重复；无示范时使用全容量统一环形Replay。

新格式为`FRONTIER_FUSED_DDQN` version4，保存Online、Target、门控、Adam、Replay、配置、计数、机器人参数及随机数状态，不嵌入低层权重。旧高层不隐式续训。Ideal→PPO适配保留网络/优化器/全局计数，清空Ideal Replay，ε按新阶段退火；默认关闭示范与CE，融合仍沿用checkpoint。

运行目录仍为`runs/frontier_fast_<UTC>/`，周期先保存再评估，最终last与最终节点不重复排名：

- checkpoint_metrics.csv：`selection_metric=ppo`，按`ppo_integrated_success_rate`、`ppo_spl`、决策数降序排序；记录PPO评估回合数、碰撞/超时/受阻率及fusion_mode，不将联合成绩标成Ideal。
- ppo_tasks_high_*.csv：周期PPO任务明细；validation seed从5000000，test从7000000。
- trace：Teacher推荐、神经首选、知识最高分首选、融合首选、真实执行动作/来源、alpha、有效性、覆盖和分散程度、原/融合Q均值/标准差、时长和奖励等。
- TensorBoard `fusion/*`：alpha采样值、batch均值/标准差/最小/最大值、知识可用率、路线覆盖、三种首选一致率、融合改变神经贪心的比例、实际由融合改变并执行的比例。
- `stability/*`：原始/融合Q绝对最大值、TD目标绝对最大值、神经/门控裁剪前梯度范数、Q超过10000与数值有限标记；`loss/*`记录TD/可选CE。
- 周期TensorBoard使用`eval/ppo_success_rate`、`eval/ppo_collision_rate`、`eval/ppo_timeout_rate`、`eval/ppo_no_safe_action_rate`、`eval/ppo_spl`及各场景PPO成功率；手动Ideal对照仍使用独立的`eval/ideal_*`。train/teacher/replay指标保留；teacher/demo_success_rate仅统计完整且全Teacher行为回合。
- config、robot_profile、progress、timing记录配置和采样/更新/评估壁钟时间。

Q异常仅记录，不自动停止、不裁剪Q或TD目标、不重试。c_max仅限制知识项尺度，**不保证神经Q均值不会发散**。降低学习率与更新比并不等于已证实解决收敛问题。

## Gazebo与旧版本

```bash
python main.py --mode eval --backend gazebo --eval-executor ppo --device cuda \
  --checkpoint runs/frontier_fast_<时间>/last.pt \
  --start -3 1 --yaw 180 --goal -5 -2 --eval-episodes 1
```

Gazebo依然使用同一观测地图和融合策略，只允许冻结PPO执行。固定地图不覆盖x=−6.5的House任务；不静默裁剪。Gazebo无真值距离场，SPL留空。原低层`eval.py`、ROS文件未改。

本轮修改前源码、配置、测试及launch备份在`backups/20261112T051913651432Z/`，runs用链接复用，没有复制或覆盖旧模型。旧纯Student version3模型可通过该备份入口评估：

```bash
python backups/20261112T051913651432Z/main.py --mode eval --device cuda \
  --checkpoint /绝对路径/旧模型.pt --eval-executor ideal
```

既有legacy_frontier_v1、legacy_high是更早的源码备份，本轮未修改，不参与新入口。当前实际检查见[tests/validation_report.md](tests/validation_report.md)。

```bash
python tests/test_frontier_ddqn.py
python tests/check_mapping.py
```

仅做基本测试与小预算流程；没有自动启动20万决策实验。窄通道的0.2 m量化、Ideal/PPO执行差距和长期收敛均需实际检验，不能用知识覆盖或短流程通过宣称成功率提升。
