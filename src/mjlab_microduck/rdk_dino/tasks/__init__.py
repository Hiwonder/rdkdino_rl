"""Register the independent rdk_dino-robot training tasks."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.tasks.microduck_ground_pick_env_cfg import MicroduckGroundPickRlCfg
from copy import deepcopy
import sys

from ..runner import RdkDinoOnPolicyRunner
from ..kick_runner import LeftKickRunner, RightKickRunner
from ..velocity_runner import VelocityRunner
from ..velstand_runner import VelStandRunner
from .rdk_dino_ball_kick_env_cfg import build_config as build_kick_config
from .rdk_dino_ground_pick_env_cfg import make_ground_pick_env_cfg
from .rdk_dino_standup_env_cfg import make_stand_config
from .rdk_dino_standup_supine_env_cfg import make_standup_supine_config
from .rdk_dino_sitstand_env_cfg import make_sitstand_config
from .rdk_dino_velstand_env_cfg import make_velstand_config
from .rdk_dino_velocity_env_cfg import make_velocity_config


# 训练和回放分别构建实例。恢复专项由训练实例显式启用，回放使用基础起姿。
# 绑定 Dino Runner，确保初始检查点的关节契约和当前模型对齐。
_stand_env, _stand_agent = make_stand_config()
_stand_play_env, _ = make_stand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-RDK_Dino",
    env_cfg=_stand_env,
    play_env_cfg=_stand_play_env,
    rl_cfg=_stand_agent,
    runner_cls=RdkDinoOnPolicyRunner,
)

_stand_supine_env, _stand_supine_agent = make_standup_supine_config()
_stand_supine_play_env, _ = make_standup_supine_config(play=True)
register_mjlab_task(
    task_id="Mjlab-StandUp-Supine-Flat-RDK_Dino",
    env_cfg=_stand_supine_env,
    play_env_cfg=_stand_supine_play_env,
    rl_cfg=_stand_supine_agent,
    runner_cls=RdkDinoOnPolicyRunner,
)

_velocity_env, _velocity_agent = make_velocity_config()
_velocity_play_env, _ = make_velocity_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-RDK_Dino",
    env_cfg=_velocity_env,
    play_env_cfg=_velocity_play_env,
    rl_cfg=_velocity_agent,
    runner_cls=VelocityRunner,
)

_sitstand_env, _sitstand_agent = make_sitstand_config()
_sitstand_play_env, _ = make_sitstand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-RDK_Dino",
    env_cfg=_sitstand_env,
    play_env_cfg=_sitstand_play_env,
    rl_cfg=_sitstand_agent,
    runner_cls=RdkDinoOnPolicyRunner,
)

_velstand_env, _velstand_agent = make_velstand_config()
_velstand_play_env, _ = make_velstand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-RDK_Dino",
    env_cfg=_velstand_env,
    play_env_cfg=_velstand_play_env,
    rl_cfg=_velstand_agent,
    runner_cls=VelStandRunner,
)

_pick_env = make_ground_pick_env_cfg()
_pick_play_env = make_ground_pick_env_cfg(play=True)
_pick_env.scene.num_envs = _pick_env.scene.terrain.num_envs = 4096
_pick_env.seed = 42
_pick_agent = deepcopy(MicroduckGroundPickRlCfg)
_pick_agent.seed = 42
_pick_agent.max_iterations = 20000
_pick_agent.save_interval = 250
_pick_agent.logger = "tensorboard"
_pick_agent.upload_model = False
_pick_agent.resume = False
_pick_agent.load_run = _pick_agent.load_checkpoint = ""
_pick_agent.experiment_name = "rdk_dino_ground_pick"
_pick_agent.run_name = "ground_pick"
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-RDK_Dino",
    env_cfg=_pick_env,
    play_env_cfg=_pick_play_env,
    rl_cfg=_pick_agent,
    runner_cls=RdkDinoOnPolicyRunner,
)

for _foot, _runner in (("left", LeftKickRunner), ("right", RightKickRunner)):
    _kick_env, _kick_agent = build_kick_config(_foot)
    _kick_play_env, _ = build_kick_config(_foot, num_envs=1, play=True)
    register_mjlab_task(
        task_id=f"Mjlab-BallKick-{_foot.capitalize()}-Flat-RDK_Dino",
        env_cfg=_kick_env,
        play_env_cfg=_kick_play_env,
        rl_cfg=_kick_agent,
        runner_cls=_runner,
    )

if (any(arg.startswith('Mjlab-') and arg.endswith('-RDK_Dino') for arg in sys.argv[1:])
        and any(arg.split('=', 1)[0] == '--init-checkpoint' for arg in sys.argv[1:])):
    # With ``python -m``, mjlab discovers plugins before argv[0] names train.py.
    # Reuse the upstream checkpoint hook for this native entry point.
    from mjlab_microduck.checkpoints import consume_init_flag, install_init_checkpoint_patch

    sys.argv[1:] = consume_init_flag(sys.argv[1:])
    install_init_checkpoint_patch()
