<div align="center">

<img src="./docs/media/hero-rdk-dino.jpg" alt="幻尔科技 RDK-Dino 强化学习与 Sim-to-Real" width="92%" />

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

RDK-Dino RL 为 Hiwonder（幻尔科技）的 **RDK-Dino** 15 自由度双足恐龙机器人（搭载 **地瓜机器人 RDK X5** 与 **15× HX-08LCM** 空心杯磁编码总线舵机）提供强化学习训练环境。项目使用 **MuJoCo Warp** 与 PPO 算法训练动态行走、摔倒起身、坐站切换、地面拾取和动态踢球策略，并完整提供 RDK-Dino 的 MJCF 仿真模型、碰撞与显示网格、BAM 执行器标定参数、任务配置、CPU 网页回放和 ONNX 导出工具。

训练栈基于 `mjlab` 与 `rsl_rl`。

---

## Sim-to-Real 实机部署效果

以下动作策略均由本仓库训练导出，直接通过 ONNX Runtime 在实体 **RDK-Dino**（RDK X5）上以 `50 Hz` 闭环运行：

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/media/motion-walking.gif" alt="RDK-Dino 动态行走策略" width="100%" /><br />
      <b>动态双足行走</b><br />
      <sub><code>Mjlab-Velocity-Flat-RDK_Dino</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/media/motion-fall-recovery.gif" alt="RDK-Dino 摔倒自主起身策略" width="100%" /><br />
      <b>摔倒自主起身</b><br />
      <sub><code>Mjlab-StandUp-Flat-RDK_Dino</code></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/media/motion-ball-kicking.gif" alt="RDK-Dino 动态踢球策略" width="100%" /><br />
      <b>动态踢球</b><br />
      <sub><code>Mjlab-BallKick-Left/Right-Flat-RDK_Dino</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/media/motion-object-grasping.gif" alt="RDK-Dino 地面拾取策略" width="100%" /><br />
      <b>嘴部地面拾取</b><br />
      <sub><code>Mjlab-GroundPick-Flat-RDK_Dino</code></sub>
    </td>
  </tr>
</table>

---

## RDK-Dino 全栈开源生态联动

| 组件 | 仓库 / 入口 | 职责定位 |
| :--- | :--- | :--- |
| **强化学习训练工程** | **[Hiwonder/rdk-dino_rl](https://github.com/Hiwonder/rdk-dino_rl)** *（本仓库）* | MuJoCo Warp PPO 训练（`mjlab` + `rsl_rl`）、RDK-Dino MJCF/网格、BAM 执行器建模与 ONNX 导出 |
| **Web 控制台 (Studio)** | **[Hiwonder/rdk-dino_studio](https://github.com/Hiwonder/rdk-dino_studio)** | 在 `:8090` 控制台「模型管理」中直接上传导出的 `.onnx` 策略并下发真机 |
| **板端主控运行时** | **[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)** | Rust 实时控制程序（`robotd`）在 RDK X5 上以 `50 Hz` 执行 ONNX 策略 |
| **在线浏览器仿真器** | **[wonderrl.hiwonder.com.cn](https://wonderrl.hiwonder.com.cn/RDKDino/Simulator/)** | 免安装浏览器快速体验双足 RL 动作策略 |

---

## 快速开始

安装 `uv`，并使用支持 CUDA 的 NVIDIA GPU（本地并发训练推荐 RTX 3060 及以上）进行训练。项目使用 Python 3.12（[uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)）。

```bash
git clone https://github.com/Hiwonder/rdk-dino_rl.git
cd rdk-dino_rl
uv sync --locked
uv run list-envs
```

如果在 DGX Spark 等 ARM 系统上下载 CUDA 软件包时超时，可以运行 `UV_HTTP_TIMEOUT=600 uv sync --locked`。

正式训练前，先用 64 个并行环境运行 5 轮冒烟测试：

```bash
uv run train Mjlab-Velocity-Flat-RDK_Dino \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run train Mjlab-Velocity-Flat-RDK_Dino --env.scene.num-envs 4096
```

## 回放、续训与导出

行走任务的训练日志与检查点保存在 `logs/rsl_rl/rdk_dino_velocity/` 下。
将 `checkpoint` 设为对应训练运行中 `model_N.pt` 文件的路径：

```bash
checkpoint=/path/to/model_N.pt

uv run play Mjlab-Velocity-Flat-RDK_Dino --checkpoint-file "$checkpoint"

uv run train Mjlab-Velocity-Flat-RDK_Dino --init-checkpoint "$checkpoint"

uv run scripts/export.py Mjlab-Velocity-Flat-RDK_Dino \
  --checkpoint-file "$checkpoint" --onnx-file walking.onnx
```

导出的 ONNX 模型已内嵌训练得到的观测归一化器。回放、续训与导出时，请使用与检查点对应的任务 ID。

### CPU MuJoCo 与 ONNX 网页回放

- **在线推理演示**：https://wonderrl.hiwonder.com.cn/RDKDino/Simulator/

<div align="center">
  <a href="https://wonderrl.hiwonder.com.cn/RDKDino/Simulator/">
    <img src="./docs/media/simulator-arena-zh.jpg" alt="RDK-Dino 浏览器仿真器 3D 物理场" width="84%" />
  </a>
</div>

在本地 CPU 上直接通过浏览器回放导出的 RDK-Dino `.onnx` 策略：

```bash
uv run scripts/rdk_dino_web_replay.py --policy /path/to/walking.onnx
```

---

## 部署到 RDK-Dino 真机（Sim-to-Real）

在 `rdk_dino_web_replay.py` 中验证策略稳定后，按以下三步即可部署到实体 RDK-Dino 恐龙机器人：

1. 将 RDK-Dino 接入 Wi-Fi，在浏览器打开 **[RDK-Dino Studio](https://github.com/Hiwonder/rdk-dino_studio)**（`http://<设备IP>:8090`）。
2. 进入「**模型管理**」页面，上传你导出的 `.onnx` 文件（例如 `walking.onnx`），并绑定到对应动作槽位（`walk`、`stand`、`sitstand`、`ground_pick`、`kick_left`、`kick_right`）。
3. 点击应用后，板端 **[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)**（`robotd`）会立即在 **RDK X5** 上通过 ONNX Runtime 以 `50 Hz` 加载执行，无需重新编译固件。

---

## RDK-Dino 任务列表

| 任务 ID | 行为说明 |
| :--- | :--- |
| `Mjlab-Velocity-Flat-RDK_Dino` | 在平地行走并跟踪速度与头部姿态指令 |
| `Mjlab-StandUp-Flat-RDK_Dino` | 从地面摔倒起身并稳定站立 |
| `Mjlab-StandUp-Supine-Flat-RDK_Dino` | 仰卧跌倒专项起身训练 |
| `Mjlab-SitStand-Flat-RDK_Dino` | 按指令在坐姿和站姿之间切换 |
| `Mjlab-GroundPick-Flat-RDK_Dino` | 低头使口部接触地面夹取物体，随后恢复站姿 |
| `Mjlab-BallKick-Left-Flat-RDK_Dino` | 用左脚动态踢球 |
| `Mjlab-BallKick-Right-Flat-RDK_Dino` | 用右脚动态踢球 |
| `Mjlab-VelStand-Rough-RDK_Dino` | 崎岖地形下的行走与起身统一策略 |

## 项目结构

- RDK-Dino 任务注册、奖励函数与训练配置：
  [任务代码](src/mjlab_microduck/rdk_dino/tasks/)
- 机器人 MJCF、碰撞/显示网格、展示模型（`.glb`）和执行器标定参数：
  [机器人资源](src/mjlab_microduck/rdk_dino/robot/rdk_dino/)
- RDK-Dino 的 BAM 执行器模型：
  [执行器实现](src/mjlab_microduck/rdk_dino/actuator/)
- 参考教师策略（ONNX）：
  [教师策略](src/mjlab_microduck/rdk_dino/teachers/)
- 策略技术文档与训练记录：
  [设计文档](docs/)

## 相关资源

- **板端主控仓库**：[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)
- **Web 控制台**：[Hiwonder/rdk-dino_studio](https://github.com/Hiwonder/rdk-dino_studio)
- **Gitee 国内镜像**：https://gitee.com/hiwonder_official/rdk-dino_rl
- **中文交流社区**：[Hiwonder 中文社区](https://forum.hiwonder.com.cn/)

## 许可证

- 训练代码、脚本与配置文件采用 [Apache-2.0 许可证](LICENSE)。
- 下列许可文件中列出的 RDK-Dino 三维模型与随仓提供的上游模型采用 **CC BY-NC-SA 4.0** 许可证：
  [RDK-Dino 模型许可](LICENSE-RDKDINO-MODELS.md) · [上游模型许可](LICENSE-MODELS.md)

## 致谢

- [WonderDuck RL](https://github.com/Hiwonder/wonderduck_rl)
- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
