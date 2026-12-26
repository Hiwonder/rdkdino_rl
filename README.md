<div align="center">

<img src="./docs/media/hero-rdk-dino.jpg" alt="Hiwonder RDK-Dino RL Training & Sim-to-Real" width="92%" />

# RDK-Dino RL

**MuJoCo Warp Reinforcement Learning & Sim-to-Real Pipeline for Hiwonder RDK-Dino**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/Models-CC%20BY--NC--SA%204.0-orange.svg)](LICENSE-RDKDINO-MODELS.md)
[![Online Simulator](https://img.shields.io/badge/Browser%20Sim-Try%20Live%20Demo-brightgreen.svg)](https://wonderrl.hiwonder.com/WonderDuck/Simulator/)
[![Main Repo](https://img.shields.io/badge/Robot%20Runtime-Hiwonder%2Frdk--dino-black.svg)](https://github.com/Hiwonder/rdk-dino)

[**Try Live Browser Simulator**](https://wonderrl.hiwonder.com/WonderDuck/Simulator/) · [**Main Robot Repo**](https://github.com/Hiwonder/rdk-dino) · [**RDK-Dino Studio**](https://github.com/Hiwonder/rdk-dino_studio) · [**Gitee Mirror**](https://gitee.com/hiwonder_official/rdk-dino_rl) · [**Community Forum**](https://forum.hiwonder.com/)

**English** | [简体中文](README.zh-CN.md)

</div>

---

Reinforcement learning training environments for Hiwonder's **RDK-Dino** 15-DOF bipedal robot dinosaur (powered by **D-Robotics RDK X5** + **15× HX-08LCM** coreless magnetic-encoder bus servos). Train walking, fall recovery (stand-up), sit-to-stand transitions, ground picking, and ball-kicking policies with PPO in **MuJoCo Warp**. This repository includes the RDK-Dino MJCF model, collision/visual meshes, fitted BAM actuator calibration parameters, task configurations, CPU web replay, and ONNX policy export tools.

The training stack is built on `mjlab` and `rsl_rl`.

---

## Sim-to-Real Showcase

Policies trained in this repository run directly at `50 Hz` on physical **RDK-Dino** hardware via ONNX Runtime:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/media/motion-walking.gif" alt="RDK-Dino Velocity Walking Policy" width="100%" /><br />
      <b>Dynamic Walking</b><br />
      <sub><code>Mjlab-Velocity-Flat-RDK_Dino</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/media/motion-fall-recovery.gif" alt="RDK-Dino Autonomous Stand-Up Policy" width="100%" /><br />
      <b>Autonomous Fall Recovery</b><br />
      <sub><code>Mjlab-StandUp-Flat-RDK_Dino</code></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/media/motion-ball-kicking.gif" alt="RDK-Dino Ball Kicking Policy" width="100%" /><br />
      <b>Dynamic Ball Kicking</b><br />
      <sub><code>Mjlab-BallKick-Left/Right-Flat-RDK_Dino</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/media/motion-object-grasping.gif" alt="RDK-Dino Ground Pick Policy" width="100%" /><br />
      <b>Ground Object Pickup</b><br />
      <sub><code>Mjlab-GroundPick-Flat-RDK_Dino</code></sub>
    </td>
  </tr>
</table>

---

## RDK-Dino Open-Source Ecosystem

| Component | Repository / Link | Role |
| :--- | :--- | :--- |
| **RL Training Stack** | **[Hiwonder/rdk-dino_rl](https://github.com/Hiwonder/rdk-dino_rl)** *(this repo)* | MuJoCo Warp PPO training (`mjlab` + `rsl_rl`), RDK-Dino MJCF/meshes, BAM actuator physics & ONNX export |
| **Web Console (Studio)** | **[Hiwonder/rdk-dino_studio](https://github.com/Hiwonder/rdk-dino_studio)** | Upload your exported `.onnx` policy into Model Management on the physical robot (`:8090`) |
| **Onboard Control Runtime** | **[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)** | Rust real-time runtime (`robotd`) executing exported `.onnx` policies at `50 Hz` on RDK X5 |
| **Online Browser Simulator** | **[wonderrl.hiwonder.com](https://wonderrl.hiwonder.com/WonderDuck/Simulator/)** | Zero-install browser sandbox for quick try-out of bipedal RL policies |

---

## Quick Start

Install `uv` and use a CUDA-capable NVIDIA GPU (RTX 3060 or better recommended for local parallel training). The project targets Python 3.12 ([uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).

```bash
git clone https://github.com/Hiwonder/rdk-dino_rl.git
cd rdk-dino_rl
uv sync --locked
uv run list-envs
```

If CUDA packages time out on ARM systems such as DGX Spark, run `UV_HTTP_TIMEOUT=600 uv sync --locked`.

Before a full run, execute a 5-iteration smoke test with 64 parallel environments:

```bash
uv run train Mjlab-Velocity-Flat-RDK_Dino \
  --env.scene.num-envs 64 --agent.max-iterations 5

uv run train Mjlab-Velocity-Flat-RDK_Dino --env.scene.num-envs 4096
```

## Replay, Resume, and Export

Training logs and checkpoints for walking are saved under `logs/rsl_rl/rdk_dino_velocity/`.
Set `checkpoint` to the `model_N.pt` file from your training run:

```bash
checkpoint=/path/to/model_N.pt

uv run play Mjlab-Velocity-Flat-RDK_Dino --checkpoint-file "$checkpoint"

uv run train Mjlab-Velocity-Flat-RDK_Dino --init-checkpoint "$checkpoint"

uv run scripts/export.py Mjlab-Velocity-Flat-RDK_Dino \
  --checkpoint-file "$checkpoint" --onnx-file walking.onnx
```

Exported ONNX policies embed the trained observation normalizer. Use the task ID matching the checkpoint for replay, resumption, and export.

### CPU MuJoCo & Browser Replay for ONNX

- **Online Inference Demo**: https://wonderrl.hiwonder.com/WonderDuck/Simulator/

<div align="center">
  <a href="https://wonderrl.hiwonder.com/WonderDuck/Simulator/">
    <img src="./docs/media/simulator-arena-en.jpg" alt="Browser Simulator 3D Arena" width="84%" />
  </a>
</div>

Replay any locally exported RDK-Dino `.onnx` policy in your browser on CPU:

```bash
uv run scripts/rdk_dino_web_replay.py --policy /path/to/walking.onnx
```

---

## Deploy to Real RDK-Dino (Sim-to-Real)

Once your exported `.onnx` policy performs reliably in `rdk_dino_web_replay.py`, deploy it onto the physical robot in three steps:

1. Connect your RDK-Dino to Wi-Fi and open **[RDK-Dino Studio](https://github.com/Hiwonder/rdk-dino_studio)** in a browser (`http://<DEVICE_IP>:8090`).
2. Open **Model Management**, upload your exported `.onnx` file (e.g., `walking.onnx`), and assign it to the corresponding behavior slot (`walk`, `stand`, `sitstand`, `ground_pick`, `kick_left`, or `kick_right`).
3. Click **Apply / Deploy** — **[Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)** (`robotd`) loads the policy into ONNX Runtime on the **RDK X5** at `50 Hz` with zero firmware reflashing.

---

## RDK-Dino Tasks

| Task ID | Behavior |
| :--- | :--- |
| `Mjlab-Velocity-Flat-RDK_Dino` | Walk on flat ground tracking velocity and head-pose commands |
| `Mjlab-StandUp-Flat-RDK_Dino` | Recover from a fall on flat ground and stabilize upright |
| `Mjlab-StandUp-Supine-Flat-RDK_Dino` | Dedicated supine fall-recovery training |
| `Mjlab-SitStand-Flat-RDK_Dino` | Transition between seated and standing poses on command |
| `Mjlab-GroundPick-Flat-RDK_Dino` | Lower the head to grasp objects on the ground and recover upright |
| `Mjlab-BallKick-Left-Flat-RDK_Dino` | Kick a ball with the left foot |
| `Mjlab-BallKick-Right-Flat-RDK_Dino` | Kick a ball with the right foot |
| `Mjlab-VelStand-Rough-RDK_Dino` | Unified walking and stand-up policy on rough terrain |

## Project Structure

- RDK-Dino task registration, reward functions, and training configs:
  [RDK-Dino Tasks](src/mjlab_microduck/rdk_dino/tasks/)
- Robot MJCF, collision/visual meshes, display `.glb`, and actuator calibration parameters:
  [RDK-Dino Robot Assets](src/mjlab_microduck/rdk_dino/robot/rdk_dino/)
- Fitted BAM actuator model implementation:
  [Actuator](src/mjlab_microduck/rdk_dino/actuator/)
- Reference teacher ONNX policies:
  [Teachers](src/mjlab_microduck/rdk_dino/teachers/)
- Policy technical notes & training logs:
  [Docs](docs/)

## Resources & Links

- **Main Robot Runtime**: [Hiwonder/rdk-dino](https://github.com/Hiwonder/rdk-dino)
- **Web Console (Studio)**: [Hiwonder/rdk-dino_studio](https://github.com/Hiwonder/rdk-dino_studio)
- **Gitee Mirror**: https://gitee.com/hiwonder_official/rdk-dino_rl
- **Community Forum**: https://forum.hiwonder.com/

## License

- Training code, scripts, and configs are licensed under the [Apache-2.0 License](LICENSE).
- The RDK-Dino robot 3D models/meshes and bundled upstream models listed below are licensed under **CC BY-NC-SA 4.0**:
  [RDK-Dino Model License](LICENSE-RDKDINO-MODELS.md) · [Upstream Model License](LICENSE-MODELS.md)

## Acknowledgments

- [WonderDuck RL](https://github.com/Hiwonder/wonderduck_rl)
- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
