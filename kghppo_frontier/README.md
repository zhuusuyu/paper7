# Frontier-PPO-Attention

高层采用与低层PPO-Attention相同的知识引导主线：

**Frontier知识 → 知识偏置注意力 → 超网络融合高斯策略 → PPO＋加权模仿。**

Frontier/Dijkstra替代低层的模糊知识载体。高层不再使用TD3、双Q、目标网络、离策略Replay或先模仿再强化的阶段切换。原 `kghtd3_attention/` 和运行记录保留作为对照，本目录独立实现，不导入参考目录中的Python模块。

**训练、评估和部署都保留同一融合策略。评估不是纯Student，也不是无规划部署。**规划只使用机器人在线观测地图，不读取仿真真值地图。

## 启动

依赖NumPy、PyTorch、TensorBoard；窗口需要Matplotlib/Tk。低层默认加载：

`../kghppo_attention_v5/runs/attention_paper/step_180000.pt`

低层Actor、Critic、Fuzzy、HyperFusion全部冻结，364维观测、真实速度输入、权重及确定性推理保持不变。`--low-checkpoint`可显式指定同格式模型。

```bash
cd /home/hnu/turtlebot3_ws/src/paper_7/kghppo_frontier

# 默认20万次高层决策，Ideal训练、冻结PPO周期评估
python main.py --device cuda --render off
# 显式选择Ideal训练（默认）或原PPO训练
python main.py --device cuda --train-executor ideal --render off
python main.py --device cuda --train-executor ppo --render off
# 可视化（坐标x向上、y向左）
python main.py --device cuda --render on
# 恢复本算法模型，训练总预算不归零
python main.py --device cuda --checkpoint runs/frontier_ppo_<UTC>/last.pt
# 完整融合策略确定性评估，默认20回合
python main.py --mode eval --device cuda --checkpoint runs/frontier_ppo_<UTC>/last.pt
# 同100个固定独立测试任务，保存逐段轨迹
python main.py --mode eval --device cuda --checkpoint runs/frontier_ppo_<UTC>/last.pt \
  --eval-suite test --trace on
# 无高层知识对照；低层仍保持原冻结Fuzzy-PPO
python main.py --device cuda --guidance off
# TensorBoard
tensorboard --logdir runs
```

手动Gazebo评估：先启动对应世界及机器人，再运行同一入口：

```bash
python main.py --mode eval --backend gazebo --device cuda \
  --checkpoint runs/frontier_ppo_<UTC>/last.pt \
  --start -3 1 --yaw 180 --goal 3 -2 --eval-episodes 1
```

目标、起点及观测必须落在固定地图覆盖内。`--scenario u_wall --scenario-seed 3 --export-world /tmp/u_wall.world --device cpu`可导出对应Sim2D场景并打印起终位姿；启动Gazebo世界仍由用户完成。ROS暂停、消息缓存、目标清理与退出停车使用现有接口。

## 文件职责

| 文件 | 职责 |
|---|---|
| main.py | 参数边界、执行、训练/融合评估、CSV和TensorBoard |
| ppo_agent.py | 高层融合PPO及原始冻结低层加载 |
| util.py | 高层注意力、Value、超网络、径向分布、rollout、在线地图和Frontier知识；原低层网络 |
| sim2d_env.py | 五类场景、真实物理/雷达、Ideal执行器、仅供奖励的真值距离场、窗口 |
| turtlebot3_env.py | 原ROS通信与Gazebo适配 |

五类场景为U型墙、死胡同、多房间、门洞、狭窄通道。新方案高层从头训练，不迁移旧TD3/DDQN高层或Replay；checkpoint标识为 `FRONTIER_PPO_ATTENTION` version2。修改前源码见`backups/before_safe_waypoints_20261116T071854Z/`，旧运行记录未改写。

## Ideal训练与PPO评估

新增 `--train-executor {ideal,ppo}`，新训练默认`ideal`。周期评估、手动评估和Gazebo部署始终使用冻结PPO，仍保留Frontier与超网络融合。

Ideal先转向，再直线移动，不模拟差速控制。参考线速度为`0.75*v_max`（默认0.15 m/s），角速度为`2/3*w_max`（默认1 rad/s）；转向和移动消耗实际仿真时间，回合时间上限仍为`timeout_steps*action_duration`，默认160秒。沿途每0.2 m、转向结束和最终停止处采集雷达并更新地图，不会直接瞬移后只观察终点。

机器人圆盘半径0.105 m，连续几何碰撞检测阻止穿墙；雷达碰撞阈值仍为0.15 m。途中首次进入最终目标0.1 m范围时成功，时间不足则只执行剩余时间允许的部分。仿真真值几何仅供环境碰撞、雷达及奖励使用，不提供给高层策略或知识模块。

Ideal与PPO共用子目标到点半径：普通子目标0.3 m，精确终点或选点时距最终目标小于0.5 m时为0.1 m。Ideal进入该范围就停止，不再总是走到子目标中心；除成功、碰撞或超时外，每段至少运行一个0.2秒名义窗口。两种执行器都检查最终目标首次安全可见、首次进入0.5 m范围的换点事件。

高层仍按每次决策扣−1，距离奖励、PPO折扣和GAE不随等效低层步数重新加权。无效提案只有在本次存在已验证安全的Teacher点时才能按下述固定规则修正；无法修正时仍不运动、总奖励−101并结束回合。

进程加载一次冻结低层用于评估，Ideal训练不调用其动作接口。训练和评估使用独立环境；trace及评估任务CSV增加`executor`字段，周期CSV仍只按PPO联合评估排名。Ideal训练表现不能当作冻结PPO联合成功率。

version2恢复训练自动沿用保存的执行器，显式指定不同执行器会在入口报错。version1仅允许`--mode eval`诊断：使用新版Teacher和安全修正，终端标明`diagnostic_v1=True`，任务CSV/汇总标明`safe_waypoints_v2`协议；这些结果不是旧版原始评估成绩，不能据此宣称新方案重训后的成功率。version1禁止续训，新方案请从头开始。无论模型用哪种执行器训练，手动评估均使用冻结PPO。

## 共享观测和网络

普通状态共 **3966维**：

- 3600维公开占据图：60×60、0.2 m/格，未知−1、自由0、占用1，行y列x，覆盖 `[-6,6)²`。
- 当前完整360束雷达，米制存储，输入网络除以3.5。
- 6维 `[x,y,sin(yaw),cos(yaw),goal_x,goal_y]`；坐标除以6。

地图只由LiDAR、里程计和真实传感器角度累计，保留−0.032 m雷达偏置及seen/log-odds机制。Teacher与神经网络读取同一三值地图和当前观测，不读取私有证据、真值距离场、未来轨迹或隐藏参考点。超出地图范围明确报错，不静默裁剪。

从已有位姿与目标坐标生成σ=0.2 m的机器人、目标两个高斯标记，与占据图组成三通道CNN输入；rollout仍只存单通道地图。

```text
地图：3×60×60 → Conv16(k3,s2,p1) →16×30×30 → Conv32 →32×15×15
      → Conv64 →64×8×8 → AvgPool4×4 →1024→128，ReLU
雷达：60扇区×6束，保留每束归一化Cartesian点
      每扇区12维点＋2维方向＋6维状态＝20维
      共享20→64→64，Tanh → score及32维特征 → 注意力汇聚32维
机器人：6→32，ReLU
Actor：拼接192维 →256→256→2，隐藏Tanh，输出高斯均值
      独立可学习log_std[2]，初值−3
Value：独立地图CNN＋360→64→32雷达MLP＋6→32状态MLP
       拼接192维 →256→256→1，隐藏Tanh，不输入动作或知识推荐
```

全局log_std由PPO学习，不采用额外探索噪声或人为噪声退火。高层动作跨米级，初值采用−3，不能把低层速度动作的−0.5直接当作相同空间扰动。

## Frontier知识与超网络融合

知识源复用公开地图的Frontier/Dijkstra：

1. 最终目标位于局部范围且通过相同安全检查时，优先推荐精确目标。
2. 否则在已知自由区域中寻找已知目标路线或可达Frontier，按已知距离、目标距离和未知收益评分。
3. 复用参考点距离场，在3.5 m内查询已知自由、与参考点连通且进展大于0.05 m的格心，不局限于路径节点。
4. 候选按实际返回的float32坐标进行批量雷达完整扫掠安全检查，按`路径距离进展−到参考路径线段的距离`取最高分，并列按行列顺序。
5. 无可靠推荐即不可用；Teacher本身不把障碍或未知格投影为推荐。

规划图只表示已知自由区拓扑，禁止穿未知区和对角墙缝；它不再宣称通过格心半径0.15 m的膨胀获得连续安全性。0.2 m分辨率下该旧膨胀根本不扩展相邻格，直接扩大一格又可能封掉窄通道。实际推荐的安全要求仍由LiDAR上0.15 m完整扫掠检查保证，不读取真值几何。

知识输出为子目标a_K、可用标记V、四方向风险及60维注意力先验。V只有0/1，表示推荐可用性，不宣称为成功概率。Frontier不是可训练模糊规则，也没有独立的教师损失网络。

方向先验：`u_i = V*max(0,cos(sector_angle_i-knowledge_heading))`。

神经注意力：`softmax(neural_logits + attention_prior_scale*stopgrad(u))`。偏置默认1，不按时间衰减，神经分数可以覆盖偏置。

超网络为 `15→64→64→2` Tanh，最后一层零初始化。输入为6维机器人状态、4维风险、V、归一化神经/知识动作各2维，全部停止梯度。softmax输出教师偏好g，初值0.5。

```text
Omega(n) = 0.8*max(1-n/10000,0)
alpha = V*[Omega + (1-Omega)*g]
a_N = radial_squash(neural_mean)
m = (1-alpha)*a_N + alpha*a_K
hybrid_mean = radial_inverse(m)
```

n为已完成高层决策数。知识有效时初始alpha=0.9；10000次后只是初始下限为0，实际alpha仍由超网络学习，知识分支继续参加训练与部署。高层对x、y使用共同alpha，保持圆域内的凸组合。

α=0时直接使用原神经高斯均值，避免反解/裁剪造成额外差异。无知识时先验为0、模仿权重为0，退回神经PPO。

## 圆域动作和安全处理

径向可逆变换：

`a = 3.5*tanh(norm(z))*z/norm(z)`。

训练从融合高斯采样z，评估使用融合均值；通过径向变换得到3.5 m圆域内的机器人坐标子目标。零点使用连续极限，不增加备用方向。

普通最小半径0.5 m；最终目标距离<0.5 m时最小半径0.1 m。半径不足的非零点仅沿原方向扩至下限。

扩半径后的提案先检查占用、未知、越界、半径及0.15 m雷达扫掠约束。提案有效就原样执行；无效且本次有已验证安全的Teacher动作时，在`Teacher点→提案`线段上固定二分12次，每次只保留安全端，最终执行安全端。此规则不搜索其他方向、不重新采样、不重跑规划，也不保证求得全局最近安全投影。未知区和障碍仍不可作为执行点。

没有可用Teacher安全端时，提案仍记为invalid_subgoal：不移动、−101、终止且不bootstrap。精确零提案也遵循相同规则：有安全端则修正，无安全端则终止。修正成功按实际运动奖励，不额外扣−100，也不把原提案记为安全。

rollout保存原始高斯样本和径向变换后的联合log probability；使用解析Jacobian及稳定零点公式。PPO重算同一次原始采样的概率，**不从扩半径或安全修正后的执行点反算概率**。安全修正使用同一状态及固定Teacher快照，是共同的执行映射，不在minibatch里重做；没有把修正点冒充原始策略采样。

## PPO、奖励与记录

Actor损失：

```text
L_actor = L_PPO_Clip
        + imitation_coef*mean[stopgrad(alpha)*mean(((a_N-stopgrad(a_K))/3.5)^2)]
```

PPO更新Actor/注意力和超网络；模仿只更新Actor/注意力，Value独立优化。Teacher不反向传播。没有双Q、目标网络、离策略Replay、示范动作概率开关或强制知识退出。

默认参数：

| 参数 | 默认 |
|---|---:|
| max-high-decisions / eval-interval-high / eval-episodes | 200000 / 10000 / 20 |
| horizon / batch-size / epochs | 256 / 64 / 10 |
| actor-lr / critic-lr | 3e-4 / 3e-4 |
| gamma / gae-lambda / clip-ratio | 0.99 / 0.95 / 0.2 |
| max-grad-norm | 0.5 |
| guidance-floor-initial / guidance-floor-steps | 0.8 / 10000 |
| imitation-coef / attention-prior-scale | 1 / 1 |
| initial-log-std | −3 |

γ和GAE按一次高层决策计算，不再用 `gamma^(k/25)`。每次决策奖励：

`100*最终到达 −1 +5*(前后A*距离之差) −100*碰撞 −100*无效点`。

- 最终距离<0.1 m且未碰撞为成功，碰撞优先。
- 无法安全修正的无效点不移动，该步为−101；不冒充物理碰撞。修正成功的动作按实际运动计分。
- 成功/碰撞/无效点不bootstrap；超时无额外罚分，保留真实最后观测价值，但GAE不跨回合。
- 真值最短距离只用于Sim2D奖励/SPL，不进入知识或网络；Gazebo不构建真值奖励地图。
- 冻结低层每0.2秒仿真时间执行动作；两种执行器共用到点标准和终点事件，PPO还保留无进展及自适应时限。回合时间仍默认160秒。

知识快照（动作、可用性、先验、风险）、采样时Ω、旧log probability和真实两端状态进入on-policy rollout。更新重算当前融合网络，使用各样本原Ω，不在minibatch中重跑规划。地图uint8、雷达/状态float32，不存规划路径或高斯标记图。

rollout满时更新；周期保存不额外触发更新，独立评估期间保留训练回合和未满rollout。正常结束更新剩余样本，再保存最终checkpoint和last.pt并评估，最终周期不重复。未结束回合不计入episode回报或结果窗口。

checkpoint保存Actor、Value、超网络、优化器、角度buffer、配置、计数、窗口及随机数状态。恢复从新回合开始，不恢复环境中间状态或未更新rollout。低层通过原checkpoint单独加载，进程内只加载一次。

输出目录 `runs/frontier_ppo_<UTC>/`：

- `high_*.pt`、最终`last.pt`；CSV按融合策略成功率、SPL、决策数排序，last不等于最佳。
- `checkpoint_metrics.csv`、每次`ppo_tasks_high_*.csv`；任务记录原提案无效数、修正数及修正距离，模型CSV记录对应比例。
- `--trace on`记录径向采样点、扩半径提案、最终执行点、`proposal_invalid_reason`、`safety_corrected`及`correction_distance`。`progress.json`保留训练期累计修正统计。
- TensorBoard：`episode/reward`、`episode/outcome_rate_100`、`eval/outcome_rate`、`eval/spl`、`guidance/weights`、`optimization/loss`。
- 终端仅输出完整评估汇总，明确标记 `policy=fused`，异常直接上抛并清理资源。

窗口显示实际执行子目标、径向采样点、知识子目标、观测自由/占用格、Frontier及参考路径、alpha/g/Omega。知识图元来自本次选点缓存，低层执行和PPO更新不会重复规划。关窗后训练继续。

## 验证和性能界限

```bash
python tests/test_frontier_ppo.py
```

测试及小预算真实冻结PPO结果见 `tests/validation_report.md`。未自动启动完整20万次训练，不用短流程、标签覆盖率或概率一致性宣称成功率达到90%/100%。

这是累计观测地图上的知识融合策略；下限归零后Frontier仍可能参与实际部署。在线栅格量化、Teacher弃权、融合均值可能落在无效区域、低层执行误差等限制仍存在，均通过真实奖励处理，不添加隐藏控制器。
