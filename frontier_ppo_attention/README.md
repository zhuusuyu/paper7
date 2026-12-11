# Frontier-PPO-Attention 分层导航

`kghppo_frontier/` 是高层 Frontier-PPO-Attention v2，负责选择连续子目标。`ppo_attention/` 是低层 PPO-Attention，负责输出线速度和角速度。高层默认用 Ideal 在 Sim2D 训练，每 10000 次高层决策保存一次并用冻结 PPO 评估 20 回合。评估使用 Frontier 和超网络融合的高层策略。

两层共用 `models/step_180000.pt`。这是此前高层一直使用的低层模型，原场景评估 20/20 成功。`models/checkpoint_metrics.csv` 保存该模型的原始评估行。已有高层权重和历史运行留在项目原来的 `kghppo_frontier/runs/` 中。

## 高层训练与评估

从本目录运行。需要 Python、NumPy、PyTorch 和 TensorBoard。打开窗口需要 Matplotlib 和 Tk。

```bash
python kghppo_frontier/main.py --device cuda --train-executor ideal --render off
```

训练记录写到 `kghppo_frontier/runs/`，默认预算为 200000 次高层决策。`--train-executor ppo` 可用于以冻结低层直接训练的新实验。Sim2D 支持 `--device cpu`。恢复训练时使用 `--checkpoint`，保存的训练执行器会自动恢复。

```bash
python kghppo_frontier/main.py --device cuda \
  --checkpoint kghppo_frontier/runs/<运行目录>/last.pt

python kghppo_frontier/main.py --mode eval --device cuda \
  --checkpoint kghppo_frontier/runs/<运行目录>/high_050000.pt
```

将命令中的 `<运行目录>` 和模型文件名替换为实际路径。默认低层模型以本目录为基准写入高层 checkpoint，因此可以跟随整个目录一起移动。`--low-checkpoint` 支持指定其他权重，目录外文件在 checkpoint 中以绝对路径记录。高层 Gazebo 评估使用 `--backend gazebo`，需提前启动对应世界和机器人，并提供起终点或单一场景配置。

## 单独运行低层

低层训练和 Gazebo 评估需要 ROS1 Noetic、Gazebo、TurtleBot3 ROS 包及 `rospkg`。先在另一个终端启动对应场景，再运行脚本。

```bash
# Stage 4 已启动时，训练低层并把新实验写入低层目录
python ppo_attention/main.py --device cuda --output-dir ppo_attention/runs

# House 已启动时，用随附的冻结低层跑固定路线
python ppo_attention/eval.py --device cuda --scene house \
  --start -3 1 --yaw 180 --goal -6.5 -2.5
```

从本目录运行高层回归测试：

```bash
python kghppo_frontier/tests/test_frontier_ppo.py
```

分享时复制整个目录。仓库的 Git 忽略规则涵盖 `.pt`，仅复制 Git 源文件时需要另外带上 `models/step_180000.pt`。
