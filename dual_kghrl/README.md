# Dual-Level Light KGHRL-TD3

底层用 64 维激光与局部目标状态输出速度。高层用滚动占据图、60 个激光扇区及目标状态输出 3.5 m 范围内的连续子目标。高层训练和评估都由同一冻结低层 TD3 Actor 执行。两层复用归一化动作、双 Critic、延迟更新、Q 尺度归一化和基于验证成功率的师生调度。

## 训练

在本目录运行，使用 NumPy、PyTorch 和 TensorBoard。两层训练使用 Sim2D。

```bash
python train_low.py --device cuda
# 从低层运行目录选定一份 LIGHT_LOW_TD3 checkpoint
LOW_MODEL=runs/low_train_时间戳/last.pt
python train_high.py --device cuda --low-checkpoint "$LOW_MODEL"
tensorboard --logdir runs
```

运行目录包含基准教师、逐任务评估、模型排名、TensorBoard 和最终 `last.pt`。高层需要用本工程训练的 `LIGHT_LOW_TD3`，旧 PPO 模型的形状和动作分布不同。`--checkpoint` 用于评估，训练从头开始。

每回合开始时以概率 `p_teacher = p_init * (1 - rho)` 选择教师，回合内保持该选择。`--p-init` 默认 0.5。高层教师临时无推荐时，该次执行学生探索动作并按学生样本记入 Replay。纯教师诊断中，这种情况记为 `teacher_abstain`。

引导开启时 `rho` 从 0 开始，每次学生验证后取 `clip(学生成功率 / 教师基准成功率, 0, 1)`。若教师基准成功率为零，首次学生验证后取 1。`--guidance off` 从开始就取 1。Actor 损失为 `rho * RL + (1 - rho) * BC`，其中 RL 做 Q 幅值归一化，BC 仅对教师执行的样本计算。若 `rho=0` 且批次没有教师样本，该批只更新 Critic 和目标网络。`rho` 与 `p_teacher` 记录在 TensorBoard、模型指标 CSV 和训练窗口里。学生成绩回落时，下次验证会提高教师回合概率和模仿权重。

## 评估

```bash
HIGH_MODEL=runs/high_train_时间戳/last.pt
python train_low.py --mode eval --device cpu --checkpoint "$LOW_MODEL" --eval-suite test
python train_high.py --mode eval --device cpu --checkpoint "$HIGH_MODEL" \
  --low-checkpoint "$LOW_MODEL" --eval-suite unseen
python train_high.py --mode eval --device cpu --low-checkpoint "$LOW_MODEL" --eval-actor teacher
```

## Sim2D 可视化

高低层的训练和评估都支持 `--render on`。训练时，教师基准、训练回合和周期验证共用一个窗口。窗口按底层控制周期刷新，关窗后当前进程继续。

```bash
python train_low.py --device cuda --render on
python train_high.py --device cuda --low-checkpoint "$LOW_MODEL" --render on
python train_high.py --mode eval --device cpu --checkpoint "$HIGH_MODEL" \
  --low-checkpoint "$LOW_MODEL" --render off --save-plots 1
```

`--save-plots N` 仅用于单独评估，保存前 N 个回合的最终画面，输出在该次评估目录的 `plots/`。无界面环境使用 Agg；实时窗口需要可用的 Matplotlib GUI 后端。两项默认关闭，常规训练无需加载 Matplotlib。画面以世界坐标展示真实轨迹，高层滚动地图按里程计坐标叠加，开启漂移时另绘制里程计轨迹。

高低层单独评估均支持 `--save-video on`。默认关闭，开启时需要安装 `imageio-ffmpeg`（`python -m pip install imageio-ffmpeg`）。每回合保存一个 1360 × 1360 的 H.264 MP4 至本次运行的 `videos/`，每个 0.2 秒控制步录制一帧（5 FPS），包含初始与结束画面。使用 `--render off` 可直接无界面导出，使用 `--render on` 可同时查看实时窗口，关窗后仍会继续录制。

```bash
python train_low.py --mode eval --device cpu \
  --checkpoint runs/low_train_20261212T020409080704Z/low_295000.pt \
  --eval-episodes 3 --render off --save-video on
```

默认学生评估使用确定性动作。标准测试 100 局，未见复合场景 50 局，验证默认高层 25 局、底层 30 局。`--eval-episodes` 调整验证集局数。`--eval-domain-rand on` 开启评估噪声随机化，`--odom-drift on|off` 控制里程计漂移（高层默认开、底层默认关）。三个评估集使用独立固定种子，训练用另一种子范围。

Sim2D 在重置时从真值几何计算起终点的最短通行栅格距离。评估只保留 `initial_distance`，成功回合的 SPL 为 `initial_distance / max(initial_distance, path_length)`，失败回合记 0。学生观测和教师均只读取在线观测，部署无需真值地图。底层和高层的最终到达半径分别为 0.15 m 和 0.20 m。

## Gazebo 与实机

在 ROS1 环境使用同一对 TD3 Actor checkpoint。Gazebo 可导出场景并打印坐标，启动导出的世界后再运行部署节点。

```bash
python train_high.py --export-world /tmp/u_wall.world --scenario u_wall --seed 3
python ros_deploy.py --backend gazebo --policy high --low-checkpoint "$LOW_MODEL" \
  --high-checkpoint "$HIGH_MODEL" --start -1 0 --goal -3 0 --yaw 180
```

将 Gazebo 命令的 `--start`、`--goal`、`--yaw` 换为导出时打印的值或 House中的任务坐标。Gazebo 位姿只通过服务初始化，之后使用 `/odom`，启动时将其原点和朝向对齐到指定的起始位姿。Gazebo 需要 `/use_sim_time=true`。

```bash
python ros_deploy.py --backend real --policy low --low-checkpoint "$LOW_MODEL" \
  --goal 1.5 0 --traj-csv real_low.csv
python ros_deploy.py --backend real --policy high --low-checkpoint "$LOW_MODEL" \
  --high-checkpoint "$HIGH_MODEL" --goal 2 1 --traj-csv real_high.csv
```

实机默认使用 `--goal-frame relative`，以启动时的机器人位置为原点、车头为正 x 轴。已有绝对里程计目标时使用 `--goal-frame odom`。控制频率为 5 Hz。任一传感器超过 0.5 s 未收到消息时停车，至少两束真实激光读数小于 0.15 m 时触发碰撞停车。轨迹记录逐帧位置、指令、推理耗时、整帧耗时和结果。部署使用学生 Actor 和在线观测。

## 运行验收

```bash
python test_core.py
python train_low.py --device cpu --max-steps 400 --start-steps 100 --eval-interval 200 --eval-episodes 4
python train_high.py --device cpu --low-checkpoint "$LOW_MODEL" --max-high-decisions 150 \
  --start-steps 50 --eval-interval-high 75 --eval-episodes 5
```

高层冒烟的 `$LOW_MODEL` 使用前一条底层冒烟生成的 `last.pt`。
