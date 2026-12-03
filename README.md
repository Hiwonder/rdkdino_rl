# RDK Dino RL

**English** | [简体中文](README.zh-CN.md)

RDK Dino RL provides reinforcement learning training environments for the Hiwonder RDK Dino bipedal robot.
It uses MuJoCo Warp and PPO to train walking, fall recovery (stand-up), sit-stand transitions, ground picking, and ball-kicking policies, together with the RDK Dino MJCF model, collision/visual meshes, actuator calibration parameters, task configurations, and ONNX export tools.

Training is built on mjlab and rsl_rl.

## Quick Start

Install `uv` and train on a CUDA-capable NVIDIA GPU. The project uses Python 3.12.
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/Hiwonder/rdkdino_rl.git
cd rdkdino_rl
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
Set `checkpoint` to the `model_N.pt` file from your training run.

```bash
checkpoint=/path/to/model_N.pt

uv run play Mjlab-Velocity-Flat-RDK_Dino --checkpoint-file "$checkpoint"

uv run train Mjlab-Velocity-Flat-RDK_Dino --init-checkpoint "$checkpoint"

uv run scripts/export.py Mjlab-Velocity-Flat-RDK_Dino \
  --checkpoint-file "$checkpoint" --onnx-file walking.onnx
```

Exported ONNX policies embed the trained observation normalizer. Use the task ID matching the checkpoint for replay, resumption, and export.

### CPU MuJoCo & Web Replay

```bash
uv run scripts/rdk_dino_web_replay.py --policy /path/to/walking.onnx
```

## RDK Dino Tasks

| Task ID | Behavior |
| --- | --- |
| `Mjlab-Velocity-Flat-RDK_Dino` | Walk on flat ground tracking velocity and head pose commands |
| `Mjlab-StandUp-Flat-RDK_Dino` | Recover from a fall on flat ground and stabilize upright |
| `Mjlab-StandUp-Supine-Flat-RDK_Dino` | Dedicated supine fall-recovery training |
| `Mjlab-SitStand-Flat-RDK_Dino` | Transition between seated and standing poses on command |
| `Mjlab-GroundPick-Flat-RDK_Dino` | Lower the head to touch the ground and recover upright |
| `Mjlab-BallKick-Left-Flat-RDK_Dino` | Kick a ball with the left foot |
| `Mjlab-BallKick-Right-Flat-RDK_Dino` | Kick a ball with the right foot |
| `Mjlab-VelStand-Rough-RDK_Dino` | Unified walking and stand-up policy on rough terrain |

## Project Structure

- RDK Dino task registration, reward functions, and training configs:
  [Tasks](src/mjlab_microduck/rdk_dino/tasks/)
- Robot MJCF, meshes, display `.glb`, and actuator calibration parameters:
  [Robot Assets](src/mjlab_microduck/rdk_dino/robot/rdk_dino/)
- BAM actuator model implementation:
  [Actuator](src/mjlab_microduck/rdk_dino/actuator/)
- Reference teacher ONNX policies:
  [Teachers](src/mjlab_microduck/rdk_dino/teachers/)

## License

Code is licensed under the Apache 2.0 License. See [LICENSE](LICENSE).

The RDK Dino robot models and bundled upstream models listed below are licensed under CC BY-NC-SA 4.0:
[RDK Dino Model License](LICENSE-RDKDINO-MODELS.md) · [Upstream Model License](LICENSE-MODELS.md)

## Acknowledgements

- [WonderDuck RL](https://github.com/Hiwonder/wonderduck_rl)
- [MicroDuck](https://github.com/pollen-robotics/microduck)
- [Microduck RL](https://github.com/pollen-robotics/microduck_rl)
- [MjLab](https://github.com/mujocolab/mjlab)
- [MuJoCo](https://mujoco.org/)
- [BAM](https://github.com/Rhoban/bam)
