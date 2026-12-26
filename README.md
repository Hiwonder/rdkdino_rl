<div align="center">

<img src="./docs/media/simulator-arena-en.jpg" alt="RDK-Dino RL Simulation & Training" width="92%" />

# RDK-Dino RL

**MuJoCo Warp Reinforcement Learning & Sim-to-Real Pipeline for Hiwonder RDK-Dino**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/Models-CC%20BY--NC--SA%204.0-orange.svg)](LICENSE-RDKDINO-MODELS.md)
[![Online Simulator](https://img.shields.io/badge/Browser%20Sim-Try%20Live%20Demo-brightgreen.svg)](https://wonderrl.hiwonder.com/RDKDino/Simulator/)
[![Main Repo](https://img.shields.io/badge/Robot%20Runtime-Hiwonder%2Frdk--dino-black.svg)](https://github.com/Hiwonder/rdk-dino)

[**Try Live Browser Simulator**](https://wonderrl.hiwonder.com/RDKDino/Simulator/) · [**Main Robot Repo**](https://github.com/Hiwonder/rdk-dino) · [**RDK-Dino Studio**](https://github.com/Hiwonder/rdk-dino_studio) · [**Gitee Mirror**](https://gitee.com/hiwonder_official/rdk-dino_rl) · [**Community Forum**](https://forum.hiwonder.com/)

**English** | [简体中文](README.zh-CN.md)

</div>

---

Reinforcement learning for Hiwonder's **RDK-Dino** bipedal robot. Train walking, fall recovery, sit-to-stand transitions, ground pickups, and ball kicks with PPO in **MuJoCo Warp**. This repository includes the RDK-Dino MJCF model, fitted BAM actuator parameters, task configurations, browser replay, and ONNX policy export.

The training stack uses `mjlab` and `rsl_rl`.

> [!TIP]
> Prefer a visual no-code workbench? Download **WonderRL Desktop** to train, evaluate, and export policies without manually managing environments:
> [Windows (.exe)](https://hiwonder-overseas.oss-us-east-1.aliyuncs.com/wonderrl/releases/latest/WonderRL-windows-x64.exe) · [macOS Apple Silicon (.dmg)](https://hiwonder-overseas.oss-us-east-1.aliyuncs.com/wonderrl/releases/latest/WonderRL-macos-arm64.dmg) · [Linux (.deb)](https://hiwonder-overseas.oss-us-east-1.aliyuncs.com/wonderrl/releases/latest/WonderRL-linux-x64.deb)

---

## RDK-Dino Open-Source Ecosystem

| Component | Repository / Link | Role |
| :--- | :--- | :--- |
| **RL Training Stack** | **[Hiwonder/rdk-dino_rl](https://github.com/Hiwonder/rdk-dino_rl)** *(this repo)* | MuJoCo Warp PPO training (`mjlab` + `rsl_rl`), RDK-Dino MJCF/meshes, BAM actuator physics & ONNX export |
| **Online Browser Simulator** | **[wonderrl.hiwonder.com](https://wonderrl.hiwonder.com/RDKDino/Simulator/)** | Zero-install quick browser try-out of built-in RDK-Dino policies |
| **Web Console (Studio)** | **[Hiwonder/rdk-dino_studio](https://github.com/Hiwonder/rdk-dino_studio)** | Upload your exported `.onnx` policy into Model Management on the physical robot (`:8090`) |
| **Onboard Control Runtime** | **[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)** | Rust real-time runtime (`robotd`) executing exported `.onnx` policies at `50 Hz` on RDK X5 |

---

## Quickstart

Install `uv` and use a CUDA-capable NVIDIA GPU (RTX 3060 or better recommended for local parallel training). The project targets Python 3.12 ([uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).

```bash
git clone https://github.com/Hiwonder/rdk-dino_rl.git
cd rdk-dino_rl
uv sync --locked
uv run list-envs
```

On ARM systems such as DGX Spark, use `UV_HTTP_TIMEOUT=600 uv sync --locked`
if downloading the CUDA wheels times out.

Run a five-iteration smoke test with 64 environments before starting a full
training run:

```bash
uv run train Mjlab-Velocity-Flat-RDK_Dino \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run train Mjlab-Velocity-Flat-RDK_Dino --env.scene.num-envs 4096
```

## Replay, resume, and export

Training logs and checkpoints for the walking task are written under
`logs/rsl_rl/rdk_dino_velocity/`. Set `checkpoint` to the path of the
`model_N.pt` file from your run.

```bash
checkpoint=/path/to/model_N.pt

uv run play Mjlab-Velocity-Flat-RDK_Dino --checkpoint-file "$checkpoint"

uv run train Mjlab-Velocity-Flat-RDK_Dino --init-checkpoint "$checkpoint"

uv run scripts/export.py Mjlab-Velocity-Flat-RDK_Dino \
  --checkpoint-file "$checkpoint" --onnx-file walking.onnx
```

The exported ONNX includes the trained observation normalizer. Use the task ID
that matches your checkpoint when replaying, resuming, or exporting it.

### Browser replay for ONNX

- **Online Inference Demo**: https://wonderrl.hiwonder.com/RDKDino/Simulator/

Replay the RDK-Dino walking policy locally in your browser on CPU:

```bash
uv run scripts/rdk_dino_web_replay.py --robot rdk-dino
```

Replay runs native CPU MuJoCo at `50 Hz` and serves an interactive Viser 3D
web viewer at `http://127.0.0.1:8084` (use `--port` to choose a different
port). The sidebar provides start/pause/reset controls, live trunk tilt and
simulation time readouts, linear/angular speed sliders, and directional
movement buttons.

---

## Deploy to Real RDK-Dino (Sim2Real)

Once your exported `.onnx` policy looks stable in simulation validation, deploy it onto the physical robot in three steps:

1. Connect your RDK-Dino to Wi-Fi and open **[RDK-Dino Studio](https://github.com/Hiwonder/rdk-dino_studio)** in a browser (`http://<DEVICE_IP>:8090`).
2. Navigate to **Model Management**, upload your exported `.onnx` (e.g., `walking.onnx`), and assign it to the corresponding behavior slot (`walk`, `stand`, `sitstand`, `ground_pick`, `kick_left`, or `kick_right`).
3. Click **Deploy / Apply** — **[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)** (`robotd`) loads the policy into ONNX Runtime on the **RDK X5** at `50 Hz` without reflashing firmware.

---

## RDK-Dino tasks

| Task ID | Behavior |
| --- | --- |
| `Mjlab-Velocity-Flat-RDK_Dino` | Track walking velocity and head-pose commands on flat terrain |
| `Mjlab-StandUp-Flat-RDK_Dino` | Rise from the ground and stabilize in a standing pose |
| `Mjlab-StandUp-Supine-Flat-RDK_Dino` | Dedicated supine fall-recovery training |
| `Mjlab-SitStand-Flat-RDK_Dino` | Transition between sitting and standing on command |
| `Mjlab-GroundPick-Flat-RDK_Dino` | Lower the jaw to the ground and return to standing |
| `Mjlab-BallKick-Left-Flat-RDK_Dino` | Kick a ball with the left foot |
| `Mjlab-BallKick-Right-Flat-RDK_Dino` | Kick a ball with the right foot |
| `Mjlab-VelStand-Rough-RDK_Dino` | Unified walking and stand-up policy on rough terrain |

## Project structure

- RDK-Dino task registration, rewards, and training configurations.
  [RDK-Dino tasks](src/mjlab_microduck/rdk_dino/tasks/)
- Robot MJCF, collision/visual meshes, display `.glb`, and actuator calibration.
  [RDK-Dino robot assets](src/mjlab_microduck/rdk_dino/robot/rdk_dino/)
- RDK-Dino's fitted BAM actuator model.
  [Actuator implementation](src/mjlab_microduck/rdk_dino/actuator/)
- Reference teacher ONNX policies.
  [Teachers](src/mjlab_microduck/rdk_dino/teachers/)

## Resources & Links

- **Main Robot Runtime**: [Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)
- **Web Console (Studio)**: [Hiwonder/rdk-dino_studio](https://github.com/Hiwonder/rdk-dino_studio)
- **Gitee Mirror**: https://gitee.com/hiwonder_official/rdk-dino_rl
- **Community Forum**: https://forum.hiwonder.com/

## License

The code is licensed under Apache 2.0. [LICENSE](LICENSE)

The RDK-Dino models and bundled upstream models listed in the following
notices are licensed under CC BY-NC-SA 4.0.
[RDK-Dino model license](LICENSE-RDKDINO-MODELS.md) · [Upstream model license](LICENSE-MODELS.md)

## Acknowledgments

- [WonderDuck RL](https://github.com/Hiwonder/wonderduck_rl)
- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
