"""RDK_Dino 训练检查点和部署导出的约定。

PT 用于恢复训练，记录当前模型的关节契约以及课程相关状态。ONNX 用于
部署，额外声明碰撞配置、BAM 标定和动作通道对应关系。
"""

import math
import os
from pathlib import Path

import torch
import wandb
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.rl.runner import MjlabOnPolicyRunner

from .fitted_control import attach_policy_calibration, environment_calibration
from .policy_metadata import get_policy_metadata
from .robot.contact_profiles import training_contact_profile


class RdkDinoOnPolicyRunner(MjlabOnPolicyRunner):
    """在 mjlab 的训练流程上校验模型引用，并保存带动作通道元数据的策略。"""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        """先让 PPO 引用运行中的对称配置，再生成可序列化的记录副本。"""
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        algorithm = train_cfg.get("algorithm", {})
        symmetry = algorithm.get("symmetry_cfg")
        if isinstance(symmetry, dict) and "_env" in symmetry:
            algorithm["symmetry_cfg"] = {k: v for k, v in symmetry.items() if k != "_env"}

    @staticmethod
    def _robot_joint_contract(robot):
        """用当前模型顺序记录主动关节名称和 HOME，识别同维度但不同通道的模型。"""
        indices = [i for i, name in enumerate(robot.joint_names) if not name.startswith("passive_")]
        return {
            "joint_names": [robot.joint_names[i] for i in indices],
            "home": robot.data.default_joint_pos[0, indices].cpu().tolist(),
        }

    def _joint_contract(self):
        """显式动作参考与默认 HOME 不同时，一并绑定到检查点。"""
        contract = self._robot_joint_contract(self.env.unwrapped.scene["robot"])
        action = self.env.unwrapped.action_manager.get_term("joint_pos")
        if isinstance(action.cfg.offset, dict) and not action.cfg.use_default_offset:
            contract["policy_reference"] = action.offset[0].cpu().tolist()
        return contract

    def save(self, path, infos=None):
        """先保存可续训状态，再导出带有当前模型约定的 ONNX。"""
        infos = dict(infos or {}, joint_contract=self._joint_contract())
        infos["action_limit_origin_step"] = int(
            getattr(self.env.unwrapped, "action_limit_origin_step", 0))
        architecture = getattr(self.alg.get_policy(), "recipe_name", None)
        if architecture:
            infos["actor_architecture"] = architecture
        MjlabOnPolicyRunner.save(self, path, infos)
        policy_dir, filename, onnx_path = self._get_export_paths(path)
        self.export_policy_to_onnx(str(policy_dir), filename)
        run_name = wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
        metadata = get_policy_metadata(self.env.unwrapped, run_name)
        if architecture:
            metadata["actor_architecture"] = architecture
        attach_metadata_to_onnx(str(onnx_path), metadata)
        if self.logger.logger_type == "wandb" and self.cfg["upload_model"]:
            wandb.save(str(onnx_path), base_path=str(policy_dir))

    def export_policy_to_onnx(self, path, filename="policy.onnx", verbose=False):
        """导出推理用的确定性策略，保留策略导出器的观测归一化。"""
        policy = self.alg.get_policy().as_onnx(verbose=verbose)
        # 训练若启用了 runner 动作裁剪，确定性图也应在相同边界内输出。
        clip_actions = self.cfg["clip_actions"]
        if clip_actions is not None:
            policy.deterministic_output = torch.nn.Sequential(
                policy.deterministic_output, torch.nn.Hardtanh(-clip_actions, clip_actions))
        policy.cpu().eval()
        Path(path).mkdir(parents=True, exist_ok=True)
        output = Path(path) / filename
        torch.onnx.export(
            policy, policy.get_dummy_inputs(), str(output), export_params=True,
            opset_version=18, verbose=verbose, input_names=policy.input_names,
            output_names=policy.output_names, dynamic_axes={}, dynamo=False)
        robot_cfg = self.env.unwrapped.cfg.scene.entities["robot"]
        attach_metadata_to_onnx(str(output), {
            "collision_profile": training_contact_profile(robot_cfg.spec_fn)})
        calibration = environment_calibration(self.env.unwrapped.cfg)
        if calibration is not None:
            attach_policy_calibration(output, calibration)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        """按当前机器人契约校验检查点，再恢复训练状态和课程。"""
        # 先在 CPU 检查保存时的关节契约，再由父类把选中的训练状态加载到指定设备。
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if (saved.get("infos") or {}).get("joint_contract") != self._joint_contract():
            raise ValueError("Checkpoint joint names or HOME differ from the current robot")
        architecture = (saved.get("infos") or {}).get("actor_architecture")
        if architecture and architecture != getattr(self.alg.get_policy(), "recipe_name", None):
            raise ValueError("Checkpoint actor architecture differs from the configured policy")
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        if infos and "action_limit_origin_step" in infos:
            self.env.unwrapped.action_limit_origin_step = int(infos["action_limit_origin_step"])
        # Adam 的参数组会恢复已调过的学习率，同步 PPO 使用的标量以继续自适应调度。
        if load_cfg is None or load_cfg.get("optimizer"):
            rates = {group["lr"] for group in saved["optimizer_state_dict"]["param_groups"]}
            if len(rates) != 1 or not all(math.isfinite(rate) and rate > 0. for rate in rates):
                raise ValueError("Checkpoint has inconsistent optimizer learning rates")
            self.alg.learning_rate = rates.pop()
        # 同任务续训从已完成轮次的下一轮开始。父类加载补丁负责 warm start 归零。
        # 加载后重置，使第一批 rollout 使用恢复后的课程，而不是构建时的初始配置。
        if load_cfg is None or load_cfg.get("iteration"):
            if os.environ.get("MICRODUCK_WARM_START", "") in ("", "0"):
                self.current_learning_iteration = saved["iter"] + 1
            self.env.reset()
        return infos
