# 连续子目标TD3＋Frontier教师＋冻结PPO-Attention

本目录独立实现连续高层，`kghppo_attention_v5/`保持原样。高层输出局部连续子目标，低层继续加载原18万步PPO-Attention，Actor/Critic/Fuzzy/HyperFusion完整冻结。没有225动作输出、离散动作Mask、高层模糊规则、知识Q融合或门控。

## 使用

依赖NumPy、PyTorch、TensorBoard；显示窗口需Matplotlib/Tk。原低层默认位于 `../kghppo_attention_v5/runs/attention_paper/step_180000.pt`，可用 `--low-checkpoint`替换为兼容模型文件，不导入V5的Python模块。

```bash
cd /home/hnu/turtlebot3_ws/src/paper_7/kghtd3_attention

# 默认：20万高层决策，Ideal训练，每万次保存后冻结PPO评估20回合
python main.py --device cuda --render on

# 关闭窗口
python main.py --device cuda --render off

# 无教师对照：关闭实际动作示范和Actor模仿
python main.py --device cuda --guidance off

# 恢复本算法v1模型，总预算继续累计
python main.py --device cuda --checkpoint runs/frontier_td3_<UTC>/last.pt

# 纯Actor＋冻结PPO，默认20个固定验证任务
python main.py --mode eval --device cuda --checkpoint runs/frontier_td3_<UTC>/last.pt

# 固定100任务，Ideal/PPO配对比较，评估不调用Teacher
python main.py --mode eval --device cuda --checkpoint runs/frontier_td3_<UTC>/last.pt \
  --eval-executor both --eval-suite test --trace on
```

从头运行不需要高层checkpoint；不支持旧DDQN模型/Replay迁移。恢复时保持原seed、scenario、timeout、guidance和训练执行器；学习率、噪声、调度等从checkpoint恢复。无引导模型恢复需显式保留`--guidance off`。

Ideal训练期间不调用低层；进程启动只加载一次低层供周期PPO评估，使用独立Sim2D环境，不启动Gazebo、不打断训练回合，不将评估样本或控制步计入训练预算。手动评估支持`ideal/ppo/both`，默认ppo。周期保存/评估间隔默认10000；正常结束执行一次，最终节点不重复。

## 状态和网络

状态为在线占据图3600维＋机器人8维，共**3608维**：

- 地图：int8[60,60]，0.2 m/格，未知−1、自由0、障碍1，行y列x，覆盖`[-6,6)²`。
- 向量：`x,y,sin(yaw),cos(yaw),goal_x,goal_y,v,w`；位置除以6，速度除以原上限。
- 地图只由实际LiDAR/Odometry累计，seen/log-odds/雷达偏置等沿用V5；越界报错，不静默裁剪。无历史帧、访问记忆或候选特征。

Actor与两个Critic各有**独立**状态编码器：

```text
地图：1×60×60 → Conv16(k3,s2,p1) →16×30×30 → Conv32 →32×15×15
     → Conv64 →64×8×8 → AdaptiveAvgPool4×4 →1024→128，ReLU
机器人：8→32，ReLU
拼接：160维
Actor：160→256→2，ReLU/Tanh，输出归一化距离/方向参数
每个Critic：拼接2维归一化Cartesian提案，162→256→256→1，ReLU
```

低层364维观测、速度范围、网络、策略分布和确定性调用全部保持原实现。

## 圆形动作和安全层

Actor的两个Tanh参数为u_r/u_theta：

```text
r_min = 0.1 m    最终目标距离<0.5 m
        0.5 m    其他状态
r = r_min + (u_r+1)/2 × (3.5-r_min)
theta = pi × u_theta
proposal = [r*cos(theta), r*sin(theta)] / 3.5
```

提案位于机器人坐标系的圆域上界内；普通动作有内半径约束，不是x/y独立的方形区域。Critic与模仿均使用归一化Cartesian坐标，不直接比较角度，因此±π两侧物理上接近的点仍接近。

连续点统一通过原LiDAR扫掠圆盘几何检查，保留0.15 m安全距离、相邻束角度裕量和雷达后置0.032 m偏置：

1. 提案安全则直接执行。
2. 提案不安全时，检查相同方向的r_min；可行则固定12次二分缩短半径，保持方向不变。
3. r_min仍不安全时独立记录`invalid_subgoal`，停车、结束回合并罚−100，不旋转到其他方向、不匹配225点、不用Teacher兜底。

**动作语义：Critic评价原始提案经过环境安全层后的后果。**Replay分别保存proposal与executed_action，二者都为局部Cartesian/3.5；Critic和Actor目标使用proposal，executed_action只用于真实执行记录和诊断。无效动作的执行坐标填0并由action_valid=False标记，不表示机器人执行了零位移目标。目标网络不再次调用安全层，学习的是同一“提案→安全层→执行”环境的回报。

例如提出前进2 m，安全层只允许0.8 m：环境执行0.8 m，得到的回报训练Q(s,提案2 m)，并明确记录实际执行0.8 m。

## Teacher和TD3学习

Teacher只在训练且引导系数非零时运行：安全直达最终目标优先；否则复用公开观测地图上的Frontier、八邻接Dijkstra和信息收益选择参考目标。未知不当自由，不穿对角墙角，不维护隐藏anchor。沿参考路径选择3.5 m内、满足最小半径、雷达扫掠安全且路径进展>0.05 m的最远可执行路点。标签不经过225点量化；无可靠标签则弃权。

Teacher只通过公共地图和机器人状态规划；原始雷达只用于Teacher/Actor共用的安全几何检测。仿真真值几何和距离场只用于环境物理、奖励和统计，不提供给策略或Teacher。

n为动作前已完成的累计高层决策数：

```text
g(n)=1                       n<50000
     (120000-n)/70000         50000<=n<120000
     0                       n>=120000
p_teacher=g(n)
lambda_imitation=0.5*g(n)
```

Teacher有效时以g概率选择其动作，否则使用带探索噪声的Actor提案；不平均两个坐标。Teacher无标签时使用Actor并记录回退。第12万次后停止查询Teacher，旧标签不产生模仿梯度，但历史真实经验继续用于TD。评估从始至终只用确定性Actor及安全层。

Critic目标：

```text
y = reward + bootstrap × 0.99^(equivalent_low_steps/25) × min(Q1_target,Q2_target)
```

目标Actor输出的归一化极坐标参数加平滑噪声后裁剪到[-1,1]，再转成Cartesian提案。探索噪声标准差0.1；目标噪声标准差0.1、裁剪0.2，均作用于极坐标参数。

两个Critic使用MSE，损失相加；每条transition更新一次。Actor每两次Critic更新一次：

```text
L_actor = -mean(Q1(s,proposal_actor))
          + 0.5*g(n)*mean_teacher_valid(||proposal_actor-proposal_teacher||²)
```

Actor更新时冻结Critic参数，Critic仍可对动作求导。模仿只更新Actor；目标网络无梯度，只在Actor更新后以tau=0.005软更新。Actor/Critic学习率各1e-4，梯度上限0.5，batch64、warmup256，Replay50000。没有CE、epsilon-greedy或Q值融合。

奖励沿用：`+100成功−100碰撞−0.1*等效低层步数＋5*真值最短路距离改善`；无效提案额外−100。成功、碰撞和无效提案不bootstrap，超时/预算截断使用真实下一状态bootstrap。

普通PPO子目标沿用0.3 m到达、停滞与自适应时限；子目标距最终目标<0.1 m时采用0.1 m精细到达、6 s停滞窗口。最终成功仍为实际距离<0.1 m，碰撞优先。Ideal运动、沿途观测、800×0.2=160 s时间预算保持V5实现。

## 保存、日志和显示

新格式`FRONTIER_TD3` version1保存Actor、双Critic及目标、两个优化器、Replay、配置、计数和NumPy/Torch随机状态；不嵌入低层模型。Replay地图uint8、向量/动作float32；每条约7305字节，50000条约365.25 MB（十进制，不含模型/优化器/batch）。示范25%分区采样沿用V5，每条经验只存一次，批内不重复；guidance off使用统一环形池。

训练目录`runs/frontier_td3_<UTC>/`：

- `high_*.pt`、最终`last.pt`；先保存再评估，last不重复占排名行。
- `checkpoint_metrics.csv`按PPO联合成功率、SPL、决策数排序；未完成评估行留空。
- `ppo_tasks_high_*.csv`为周期任务明细。固定validation seeds从5000000、test从7000000开始，五类场景轮流评估。
- `--trace on`记录训练segments及周期PPO segments，区分Actor提案、Teacher提案、最终提案、实际执行点、缩短距离、行为来源、时长和奖励。
- TensorBoard记录训练回报/四种结果率、教师有效率/执行率、共同退火、缩短率、无效动作率、Replay来源、双Q/TD目标及梯度尺度、Actor RL/模仿损失、PPO评估结果。
- Q异常仅记录，不自动停止、不裁剪Q或TD目标、不重试。

窗口：橙色轨迹、蓝色机器人、绿色最终目标、紫色三角为实际执行子目标、黄色叉为安全处理前提案；粉色方块和青色Frontier/路线只在训练中有Teacher标签时显示。灰色/黑色点为观测地图，墙体仅供显示。坐标继续x向上、y向左。手动关窗后训练继续。

## Gazebo

通信和低层适配器从V5逐字节保留，只允许PPO执行。启动对应Gazebo场景后：

```bash
python main.py --mode eval --backend gazebo --eval-executor ppo --device cuda \
  --checkpoint runs/frontier_td3_<UTC>/last.pt \
  --start -3 1 --yaw 180 --goal -5 -2 --eval-episodes 1
```

地图仍限定[-6,6)²，超范围明确报错；Gazebo没有真值距离场，SPL留空。低层原`eval.py`也原样保留，独立低层评估如需模型目录请显式指向V5的attention_paper；连续高层使用本目录main.py。

## 验证

```bash
python tests/test_td3.py
python tests/check_mapping.py
python tests/check_imitation.py --steps 500
```

实际结果见[tests/validation_report.md](tests/validation_report.md)及[拟合数据](tests/imitation_result.json)。只运行基本测试、固定教师拟合与小预算交互，不自动启动20万决策训练。当前监督拟合仍有残差；0.2 m建图也不能无损保留所有窄通道。Ideal/PPO执行差距和完整导航效果需要后续实际评估，不能由测试通过推断成功率改善。
