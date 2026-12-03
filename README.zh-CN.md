# RDK Dino RL

[English](README.md) | **简体中文**

RDK Dino RL 为 Hiwonder（幻尔科技）的 RDK Dino 双足机器人提供强化学习训练环境。
项目使用 MuJoCo Warp 和 PPO 训练行走、跌倒起身、坐站切换、地面拾取和踢球策略，
并提供 RDK Dino 的 MJCF 仿真模型、碰撞与显示网格、执行器标定参数、任务配置和 ONNX 导出工具。

训练基于 mjlab 和 rsl_rl。

## 快速开始

安装 uv，并使用支持 CUDA 的 NVIDIA GPU 进行训练。项目使用 Python 3.12。
[uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/Hiwonder/rdkdino_rl.git
cd rdkdino_rl
uv sync --locked
uv run list-envs
```

如果在 DGX Spark 等 ARM 系统上下载 CUDA 软件包时超时，
可以运行 `UV_HTTP_TIMEOUT=600 uv sync --locked`。

正式训练前，先用 64 个并行环境运行 5 轮冒烟测试：

```bash
uv run train Mjlab-Velocity-Flat-RDK_Dino \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run train Mjlab-Velocity-Flat-RDK_Dino --env.scene.num-envs 4096
```

## 回放、续训与导出

行走任务的训练日志与检查点保存在 `logs/rsl_rl/rdk_dino_velocity/` 下。
将 `checkpoint` 设为对应训练运行中 `model_N.pt` 文件的路径。

```bash
checkpoint=/path/to/model_N.pt

uv run play Mjlab-Velocity-Flat-RDK_Dino --checkpoint-file "$checkpoint"

uv run train Mjlab-Velocity-Flat-RDK_Dino --init-checkpoint "$checkpoint"

uv run scripts/export.py Mjlab-Velocity-Flat-RDK_Dino \
  --checkpoint-file "$checkpoint" --onnx-file walking.onnx
```

导出的 ONNX 模型包含训练得到的观测归一化器。回放、续训与导出时，
请使用与检查点对应的任务 ID。

### CPU MuJoCo 网页回放

```bash
uv run scripts/rdk_dino_web_replay.py --policy /path/to/walking.onnx
```

## RDK Dino 任务

| 任务 ID | 行为 |
| --- | --- |
| `Mjlab-Velocity-Flat-RDK_Dino` | 在平地行走并跟踪速度与头部姿态指令 |
| `Mjlab-StandUp-Flat-RDK_Dino` | 从地面起身并稳定站立 |
| `Mjlab-StandUp-Supine-Flat-RDK_Dino` | 仰卧跌倒专项起身训练 |
| `Mjlab-SitStand-Flat-RDK_Dino` | 按指令在坐姿和站姿之间切换 |
| `Mjlab-GroundPick-Flat-RDK_Dino` | 低头使口部接触地面，随后恢复站姿 |
| `Mjlab-BallKick-Left-Flat-RDK_Dino` | 用左脚踢球 |
| `Mjlab-BallKick-Right-Flat-RDK_Dino` | 用右脚踢球 |
| `Mjlab-VelStand-Rough-RDK_Dino` | 崎岖地形下的行走与起身统一策略 |

## 项目结构

- RDK Dino 任务注册、奖励函数与训练配置：
  [任务代码](src/mjlab_microduck/rdk_dino/tasks/)
- 机器人 MJCF、网格、显示模型（`.glb`）和执行器标定参数：
  [机器人资源](src/mjlab_microduck/rdk_dino/robot/rdk_dino/)
- RDK Dino 的 BAM 执行器模型：
  [执行器实现](src/mjlab_microduck/rdk_dino/actuator/)
- 参考教师策略（ONNX）：
  [教师策略](src/mjlab_microduck/rdk_dino/teachers/)

## 许可证

代码采用 Apache 2.0 许可证。[LICENSE](LICENSE)

下列许可文件中列出的 RDK Dino 模型和随仓提供的上游模型采用 CC BY-NC-SA 4.0 许可证。
[RDK Dino 模型许可](LICENSE-RDKDINO-MODELS.md) · [上游模型许可](LICENSE-MODELS.md)

## 致谢

- [WonderDuck RL](https://github.com/Hiwonder/wonderduck_rl)
- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
