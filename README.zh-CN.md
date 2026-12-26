<div align="center">

<img src="./docs/media/simulator-arena-zh.jpg" alt="RDK-Dino RL 强化学习与网页仿真" width="92%" />

# RDK-Dino RL

**RDK-Dino 双足恐龙机器人 MuJoCo Warp 强化学习训练与 Sim-to-Real 部署工程**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/Models-CC%20BY--NC--SA%204.0-orange.svg)](LICENSE-RDKDINO-MODELS.md)
[![Online Simulator](https://img.shields.io/badge/在线仿真器-立即体验-brightgreen.svg)](https://wonderrl.hiwonder.com.cn/RDKDino/Simulator/)
[![Main Repo](https://img.shields.io/badge/板端主仓-Hiwonder%2Frdk--dino-black.svg)](https://github.com/Hiwonder/rdk-dino)

[**体验在线浏览器仿真器**](https://wonderrl.hiwonder.com.cn/RDKDino/Simulator/) · [**板端主仓库**](https://github.com/Hiwonder/rdk-dino) · [**RDK-Dino Studio**](https://github.com/Hiwonder/rdk-dino_studio) · [**Gitee 国内镜像**](https://gitee.com/hiwonder_official/rdk-dino_rl) · [**中文社区**](https://forum.hiwonder.com.cn/)

[English](README.md) | **简体中文**

</div>

---

RDK-Dino RL 为 Hiwonder 的 **RDK-Dino** 双足恐龙机器人提供强化学习训练环境。
项目使用 MuJoCo Warp 和 PPO 训练行走、跌倒恢复、坐站切换、地面拾取和踢球策略，
并提供 RDK-Dino 的 MJCF 模型、执行器标定参数、任务配置、浏览器回放和 ONNX 导出工具。

训练基于 `mjlab` 和 `rsl_rl`。

> [!TIP]
> 如果你更倾向零代码可视化训练，可直接下载 **WonderRL 桌面端**（内置 PPO 训练、仿真预览与导出流程）：
> [Windows (.exe)](https://wonder-hub.oss-cn-shenzhen.aliyuncs.com/wonderrl/releases/latest/WonderRL-windows-x64.exe) · [macOS Apple Silicon (.dmg)](https://wonder-hub.oss-cn-shenzhen.aliyuncs.com/wonderrl/releases/latest/WonderRL-macos-arm64.dmg) · [Linux (.deb)](https://wonder-hub.oss-cn-shenzhen.aliyuncs.com/wonderrl/releases/latest/WonderRL-linux-x64.deb)

---

## RDK-Dino 全栈开源生态联动

| 组件 | 仓库 / 入口 | 职责定位 |
| :--- | :--- | :--- |
| **强化学习训练工程** | **[Hiwonder/rdk-dino_rl](https://github.com/Hiwonder/rdk-dino_rl)** *（本仓库）* | MuJoCo Warp PPO 训练（`mjlab` + `rsl_rl`）、RDK-Dino MJCF/网格、BAM 执行器建模与 ONNX 导出 |
| **在线浏览器仿真器** | **[wonderrl.hiwonder.com.cn](https://wonderrl.hiwonder.com.cn/RDKDino/Simulator/)** | 免安装浏览器快速体验内置 RDK-Dino 动作策略 |
| **Web 控制台 (Studio)** | **[Hiwonder/rdk-dino_studio](https://github.com/Hiwonder/rdk-dino_studio)** | 在 `:8090` 控制台「模型管理」中直接上传导出的 `.onnx` 策略并下发真机 |
| **板端主控运行时** | **[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)** | Rust 实时控制程序（`robotd`）在 RDK X5 上以 `50 Hz` 执行 ONNX 策略 |

---

## 快速开始

安装 `uv`，并使用支持 CUDA 的 NVIDIA GPU（本地训练推荐 RTX 3060 及以上）进行训练。项目使用 Python 3.12（[uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)）。

```bash
git clone https://github.com/Hiwonder/rdk-dino_rl.git
cd rdk-dino_rl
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

### ONNX 网页回放

- **在线推理演示**：https://wonderrl.hiwonder.com.cn/RDKDino/Simulator/

```bash
uv run scripts/rdk_dino_web_replay.py --robot rdk-dino
```

回放在 CPU 上以 `50 Hz` 运行原生 MuJoCo 物理仿真，并通过 Viser 提供交互式三维网页视图，本机打开 `http://127.0.0.1:8084` 即可查看（可用 `--port` 更换端口）。网页侧边栏提供启动/暂停/复位、实时躯干倾角与仿真时间显示、线速度/角速度滑块以及全向行走控制按钮。

---

## 部署到 RDK-Dino 真机（Sim-to-Real）

完成训练后仿真验证并确认表现稳定后，按以下三步把 `.onnx` 策略部署到实体恐龙机器人：

1. 将 RDK-Dino 接入 Wi-Fi，在浏览器打开 **[RDK-Dino Studio](https://github.com/Hiwonder/rdk-dino_studio)**（`http://<设备IP>:8090`）。
2. 进入「**模型管理**」页面，上传你导出的 `.onnx` 文件（例如 `walking.onnx`）并绑定到对应的动作槽位（`walk`、`stand`、`sitstand`、`ground_pick`、`kick_left`、`kick_right`）。
3. 点击应用后，板端 **[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)**（`robotd`）会立即加载 ONNX Runtime 策略并在 **RDK X5** 上以 `50 Hz` 控制真机，无需重新编译刷机。

---

## RDK-Dino 任务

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

- RDK-Dino 任务注册、奖励函数与训练配置。
  [任务代码](src/mjlab_microduck/rdk_dino/tasks/)
- 机器人 MJCF、碰撞与显示网格、展示 `.glb` 和执行器标定参数。
  [机器人资源](src/mjlab_microduck/rdk_dino/robot/rdk_dino/)
- RDK-Dino 的 BAM 执行器模型。
  [执行器实现](src/mjlab_microduck/rdk_dino/actuator/)
- 参考教师策略（ONNX）。
  [教师策略](src/mjlab_microduck/rdk_dino/teachers/)

## 相关资源

- **板端主仓库**：[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)
- **Web 控制台**：[Hiwonder/rdk-dino_studio](https://github.com/Hiwonder/rdk-dino_studio)
- **Gitee 国内镜像**：https://gitee.com/hiwonder_official/rdk-dino_rl
- **交流社区**：[Hiwonder 中文社区](https://forum.hiwonder.com.cn/)

## 许可证

代码采用 Apache 2.0 许可证。[LICENSE](LICENSE)

下列许可文件中列出的 RDK-Dino 模型和随仓提供的上游模型采用 CC BY-NC-SA 4.0 许可证。
[RDK-Dino 模型许可](LICENSE-RDKDINO-MODELS.md) · [上游模型许可](LICENSE-MODELS.md)

## 致谢

- [WonderDuck RL](https://github.com/Hiwonder/wonderduck_rl)
- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
