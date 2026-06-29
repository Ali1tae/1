"""Hand-only Shadow Hand training environment.

The six virtual wrist joints follow the fixed demonstration trajectory. The
policy only adjusts the 18 active Shadow Hand joints at the grasp pose.
"""

from copy import deepcopy

import torch

from isaacgymenvs.utils.torch_jit_utils import tensor_clamp, torch_rand_float

from new6test.grasp_6test import Grasp
from new6test.utils_6test import batch_linear_interpolate_poses


class HandOnlyGrasp(Grasp):
    """Reuse Grasp physics/reward while learning only the hand configuration."""

    def _prepare_robot_asset(self, asset_root, asset_file):
        result = super()._prepare_robot_asset(asset_root, asset_file)
        # shadow_simple has six virtual wrist joints. Keep this local invariant
        # even if the original Grasp implementation uses a pose-action prefix.
        self.hand_dof_start_idx = self.num_arm_dofs
        return result

    def init_configs(self, cfg):
        super().init_configs(cfg)
        if self.hand_name != "shadow_simple":
            raise ValueError(
                "HandOnlyGrasp currently requires hand=shadow_simple, "
                f"got hand={self.hand_name}"
            )
        if self.arm_controller != "qpos":
            raise ValueError(
                "HandOnlyGrasp requires task.env.armController=qpos so the "
                "virtual wrist joints can follow the reference trajectory."
            )

    def generate_reaching_plan_idx(self, env_ids, actions=None):
        """Build a fixed wrist trajectory with a policy-adjusted grasp pose.

        Policy actions are normalized hand-joint offsets in [-1, 1]. They are
        scaled by randomizeGraspPoseRange, then clamped to the URDF limits.
        """
        self.current_tracking_reference = deepcopy(self.tracking_reference)

        if actions is None:
            if self.randomize_grasp_pose:
                hand_delta = torch_rand_float(
                    -1,
                    1,
                    (len(env_ids), self.num_active_hand_dofs),
                    device=self.device,
                )
            else:
                hand_delta = torch.zeros(
                    (len(env_ids), self.num_active_hand_dofs),
                    device=self.device,
                )
        else:
            if actions.shape[-1] != self.num_active_hand_dofs:
                raise ValueError(
                    f"Expected {self.num_active_hand_dofs} policy actions, "
                    f"got {actions.shape[-1]}"
                )
            hand_delta = actions[env_ids].to(self.device)

        if self.randomize_grasp_pose:
            lift_idx = self.T_ref_start_lifting - 1
            base_grasp_pose = self.tracking_reference["hand_qpos"][
                env_ids, lift_idx
            ]
            grasp_pose = tensor_clamp(
                base_grasp_pose + hand_delta * self.randomize_grasp_pose_range,
                self.robot_dof_lower_limits[self.active_hand_dof_indices],
                self.robot_dof_upper_limits[self.active_hand_dof_indices],
            )

            hand_ref = self.current_tracking_reference["hand_qpos"][env_ids]
            initial_pose = hand_ref[:, 0]
            denominator = hand_ref[:, lift_idx] - initial_pose
            fraction = (grasp_pose - initial_pose) / (denominator + 1e-6)

            if lift_idx > 0:
                self.current_tracking_reference["hand_qpos"][
                    env_ids, :lift_idx
                ] = (
                    initial_pose.unsqueeze(1)
                    + (hand_ref[:, :lift_idx] - initial_pose.unsqueeze(1))
                    * fraction.unsqueeze(1)
                )

            self.current_tracking_reference["hand_qpos"][
                env_ids, lift_idx:
            ] = grasp_pose.unsqueeze(1)
            self.current_tracking_reference["hand_qpos"][env_ids] = tensor_clamp(
                self.current_tracking_reference["hand_qpos"][env_ids],
                self.robot_dof_lower_limits[self.active_hand_dof_indices],
                self.robot_dof_upper_limits[self.active_hand_dof_indices],
            )

        wrist_pose = self.rigid_body_states.view(-1, 13)[
            self.eef_idx[env_ids], 0:7
        ]
        wrist_pose_target = torch.cat(
            [
                self.current_tracking_reference["wrist_initobj_pos"][env_ids, 0]
                + self.object_init_states[env_ids, 0:3],
                self.current_tracking_reference["wrist_quat"][env_ids, 0],
            ],
            dim=-1,
        )

        reaching_plan, reaching_timesteps = batch_linear_interpolate_poses(
            wrist_pose,
            wrist_pose_target,
            max_trans_step=0.04 * self.cfg["env"]["interpolationStepScale"],
            max_rot_step=0.1 * self.cfg["env"]["interpolationStepScale"],
        )
        reaching_plan = reaching_plan[
            :, 1:min(self.max_episode_length, reaching_plan.shape[1])
        ]
        reaching_timesteps -= 1
        self.reaching_plan_ee[env_ids, :reaching_plan.shape[1]] = reaching_plan
        self.reaching_plan_timesteps[env_ids] = reaching_timesteps
