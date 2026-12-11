# 每万次高层决策进行冻结PPO联合评估

日期：2026-11-12。本轮仅修改main.py、README和相应测试/报告；高层模型、v4格式、低层、执行器、知识融合、奖励及安全Mask未改。

## 本轮实际检查

- `python tests/test_frontier_ddqn.py`：**47项通过，约10.3秒**，保留此前44项回归，新增3项周期PPO检查。
- 默认评估间隔10000次高层决策、评估执行器ppo；评估回合默认仍20，训练执行器仍ideal。
- 使用真实原始`attention_paper/step_180000.pt`，一次入口运行只构造一次低层Controller；Actor、Critic、FuzzyKnowledge、HyperFusion全部冻结，训练与评估后参数逐项不变。
- 实际入口使用5次训练决策、每2次评估、每次1回合、极短4控制步超时：仅在2、4、5保存后评估，训练trace严格5条且全部executor=ideal，周期任务全部executor=ppo。PPO评估样本未进入Replay或训练预算。
- 评估前后检查训练环境位置、观测地图、当前知识缓存对象、Replay大小、NumPy及Torch随机状态完全一致；使用独立Sim2D，不启动Gazebo。
- 检查周期评估开始时对应high模型已经保存；最终last不重复排名。CSV标记selection_metric=ppo，使用PPO成功率/SPL/训练决策数排序；文件为ppo_tasks_high_*.csv。
- 读取实际TensorBoard事件，确认eval/ppo_success_rate横轴为2、4、5，包含PPO SPL且无周期eval/ideal_success_rate。
- 模拟修改前v4 checkpoint的旧评估配置，从第2次决策恢复至6次：仅在4和6评估，最终节点不重复，Replay恰为6条，模型格式仍v4。
- 语法检查和git diff --check通过。本轮未启动完整20万次训练；短评估使用CPU且因刻意缩短回合均超时，只验收流程，不代表导航性能。

下面保留上一轮融合改造的历史测试记录；其中Ideal周期评估和“不加载低层”的描述仅适用于当时版本，当前周期评估已替换为冻结PPO。

---

# V5 FRONTIER_FUSED_DDQN version4 验证记录

日期：2026-11-12。仅基本测试、小预算Sim2D训练/保存/恢复/评估，没有启动完整20万次训练。Python为`/home/hnu/anaconda3/envs/turtlebot3_ws/bin/python`，CPU；当前环境CUDA不可用。

## 源码保留

修改前源码、robot_profile、README、tests、launch在`backups/20261112T051913651432Z/`，含source_sha256.json；runs链接复用原模型和记录。旧版验证报告也在该备份内。未覆盖已有模型或历史实验。

AST/逐字节检查通过：

- 原低层Actor/Critic/FuzzyKnowledge/HyperFusion、PPOAgent、GAE、364维观测处理未变。
- FrozenPPOController、PPOExecutor、IdealSubgoalExecutor、Sim2DEnv、SubgoalSpace/Mask、SubgoalProgress、SimpleDuelingQNetwork及在线建图逻辑未变。
- Teacher原planning_free/search/frontiers/information_gain/path_deviation不变，在同一规划流程上增加全候选评分。
- eval.py、turtlebot3_env.py逐字节未改。sim2d_env.py仅扩展窗口文本。

## 单元与短交互

`python tests/test_frontier_ddqn.py`：**44项通过，约7.6秒**。

- B=1/64神经前后向、融合前后向；安全Q均值保持；部分route无效时标准化知识严格置0，不污染均值/标准差；不安全动作不改写。
- 无知识精确返回原Q；零Q方差、全False下一Mask有限；选点空Mask明确拒绝，不执行argmax。
- 初始adaptive alpha=0.4；gate确实收到TD梯度；与神经网络同Adam、同裁剪；Target同步覆盖门控。
- Double DQN桩让下一知识改变融合Q排序，核对Online融合选动作、Target融合估值、相同下一知识、浮点时长折扣；终止和无下一动作不bootstrap，截断保留bootstrap。
- 可选CE只在神经分支反传，不更新门控；主方法CE=0。示范退出后TD仍更新参数，fixed/adaptive仍查询路线控制器。
- 米制完整路线评分保留负值，知识有效但Teacher无正向推荐；唯一精确终点可推荐而整组知识无效。
- 精确终点几何评分不是one-hot，共线几何并列不强行改写融合Q；动态槽位公开状态一致。
- 已知目标路线、远Frontier、死胡同向远离最终目标的出口回退、禁止斜穿墙角与未知格通过。
- float16知识评分现场/Replay一致、当前/下一知识独立快照，恢复float32；人工非近似并列排序保持。尺度上限仅限制知识项。
- 当前知识缓存来自上一步真实结束状态：连续两次决策只调用3次evaluate，复用相同知识对象；reset清缓存；更新期间使用“规划调用即报错”桩通过。
- adaptive正式评估确实调用规划与融合，epsilon=0、Teacher动作覆盖=0、执行融合安全贪心；参数不变。缺少必要控制器报错，不静默退回原Q。none基线的规划调用即报错检查通过。
- 示例来源分区、混合采样配额、不重复采样、地图/评分快照、checkpoint恢复、显式v3仅神经初始化通过。
- 原五种场景分别进行Ideal/PPO短交互；高层更新前后低层四个模块参数逐项相同，全部requires_grad=False。
- Matplotlib Agg离屏窗口绘制与关闭通过，无PatchCollection图例警告。未验证真实桌面Tk。

Replay每行9126字节，50000条预分配数组约**456.3 MB**（十进制），其中新增两端知识68.8 MB；不含模型、优化器、临时batch和渲染。测试只按小容量实际分配后按行测算，未无故分配完整大池。

## 真实CLI小预算

产物在`/tmp/frontier_v4_final_*`，未写入原runs。默认主方法另在`/tmp/frontier_fused_smoke/`完成6决策训练。

统一缩小参数：总6高层决策、每3次保存/评估1回合、回合仅4个等效控制步、batch2、warmup2、Replay32、示范边界2、退出边界5。学习率1e-4，每条经验更新1次。

1. none、fixed、adaptive且teacher-rollout off、none且teacher-ce on分别完成训练、两次保存/验证；CSV各2行、trace严格6行，last不重复排名。
2. none默认rollout=off/CE=off，无规划查询；fixed初始及后续alpha约0.4。无示范adaptive6步全部来自Student，记录alpha从0.4更新至约0.3998，说明门控确实更新，并非固定常数。
3. none/fixed/adaptive分别从6决策checkpoint恢复至10，保存配置、计数与Replay正确；恢复不把关闭的示范或CE重新打开。
4. 三种模式完成手动Ideal评估；adaptive同一个checkpoint分别执行Ideal和PPO，汇总标注执行器与fusion模式。使用原完整低层checkpoint，无Teacher动作覆盖，融合未关闭。
5. 旧guidance与新开关冲突报错；checkpoint融合模式与显式新模式冲突报错；旧v3 checkpoint被新恢复入口拒绝。
6. 显式`--init-high-from-v3`加载旧小预算v3模型后正常开始全新训练，打印迁移说明；单元测试核对optimizer、Replay、计数未迁移，门控重新初始化，Target重新同步。
7. 已不存在的低层路径不影响Ideal训练和周期验证；只有联合PPO评估才读取低层模型。
8. 读取实际TensorBoard事件，确认alpha采样及分布统计、实际融合改变比例、原/融合Q、TD目标与门控梯度等10项必要标签存在；checkpoint实际含门控权重且标识为version4。

这里故意把回合预算设得极短，上述评估全部超时。**这些结果只验收接口，不是导航性能或成功率改善证据。**

## 地图量化复查

重新运行`python tests/check_mapping.py`，24条结果与现有测量一致：

- 0.3 m直通道对齐offset=0时观测地图不连通；offset=0.1时连通。
- 本次0.4/0.6/0.8/1.2 m直通道和0.3～1.2 m横向门洞，在测试的两种对齐下连通。
- 四个固定narrow验证样例（seed5000004、5000009、5000014、5000019）沿通道骨架观测后连通。

这是特定传感器建图与栅格对齐的测量，不是任意窄门、任意观察位置均可靠的保证。没有改变原场景或放宽安全Mask。

## 限制

- CUDA、真实Tk和在线Gazebo未运行；联合接口验证使用CPU Sim2D与真实冻结PPO参数。
- 只做短流程，未启动完整20万决策训练、长评估或成功率实验；不能声称收敛改善或达到90%以上。
- 正式fixed/adaptive成绩包含Frontier/Dijkstra知识控制器，不能标成无规划纯Student结果。原纯Student结果应通过备份入口单独复现。
- Q异常只记录、不停机、不裁剪Q或TD目标；知识尺度c_max不约束神经Q均值，降低学习率/更新比不能视为已解决价值发散。
- Ideal和冻结PPO仍有执行/观测分布差异，最终应分别报告Ideal与PPO联合成绩。
