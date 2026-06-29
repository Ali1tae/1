"""PPO runner for a frozen baseline policy plus a residual policy."""

import hashlib
import os
import statistics
import time
from collections import deque

import torch

from new6test.module_6test import ActorCritic
from new6test.storage_6test import RolloutStorage
from new6test.tilted_ppo_6test import TiltedPPO


class ResidualRolloutStorage(RolloutStorage):
    def __init__(
        self,
        *args,
        per_angle_advantage=True,
        advantage_eps=1e-8,
        advantage_min_samples=32,
        inactive_angle_ids=(),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.angle_ids = torch.zeros(
            self.num_transitions_per_env,
            self.num_envs,
            1,
            dtype=torch.long,
            device=self.device,
        )
        self.per_angle_advantage = per_angle_advantage
        self.advantage_eps = float(advantage_eps)
        self.advantage_min_samples = int(advantage_min_samples)
        self.inactive_angle_ids = {
            int(angle_id) for angle_id in inactive_angle_ids
        }

    def add_residual_transition(
        self,
        observations,
        states,
        actions,
        rewards,
        dones,
        values,
        actions_log_prob,
        mu,
        sigma,
        angle_id,
    ):
        step = self.step
        super().add_transitions(
            observations,
            states,
            actions,
            rewards,
            dones,
            values,
            actions_log_prob,
            mu,
            sigma,
        )
        self.angle_ids[step].fill_(int(angle_id))

    def compute_returns(self, last_values=None, gamma=None, lam=None):
        self.returns.copy_(self.rewards)
        raw_advantages = self.rewards - self.values
        if not self.per_angle_advantage:
            self.advantages.copy_(
                (raw_advantages - raw_advantages.mean())
                / (raw_advantages.std(unbiased=False) + self.advantage_eps)
            )
            return

        self.advantages.zero_()
        active_advantages = self.advantages[:self.step]
        for angle_id in torch.unique(self.angle_ids[:self.step]):
            mask = self.angle_ids[:self.step] == angle_id
            values = raw_advantages[:self.step][mask]
            if int(angle_id.item()) in self.inactive_angle_ids:
                normalized = torch.zeros_like(values)
            elif values.numel() < self.advantage_min_samples:
                normalized = values
            else:
                normalized = (
                    values - values.mean()
                ) / (values.std(unbiased=False) + self.advantage_eps)
            active_advantages[mask] = normalized


class ResidualPPO(TiltedPPO):
    """Train only residual actions while a legacy hand policy stays frozen."""

    CHECKPOINT_VERSION = 2

    def __init__(
        self,
        *args,
        baseline_checkpoint,
        residual_metadata,
        per_angle_advantage=True,
        advantage_eps=1e-8,
        advantage_min_samples=32,
        zero_inactive_angle_advantage=True,
        freeze_residual_backbone=True,
        initialize_residual_features=True,
        force_stability_test=False,
        force_magnitude=0.5,
        force_test_steps=30,
        force_test_rounds=5,
        force_displacement_threshold=0.15,
        force_height_threshold=0.05,
        force_directions=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.baseline_checkpoint = os.path.abspath(baseline_checkpoint)
        self.residual_metadata = dict(residual_metadata)
        self.baseline_checkpoint_hash = self._sha256(
            self.baseline_checkpoint
        )

        # Force stability test config
        self.force_stability_test = bool(force_stability_test)
        self.force_magnitude = float(force_magnitude)
        self.force_test_steps = int(force_test_steps)
        self.force_test_rounds = int(force_test_rounds)
        self.force_displacement_threshold = float(
            force_displacement_threshold
        )
        self.force_height_threshold = float(force_height_threshold)
        if force_directions is None:
            # Default 6 directions: +X, -X, +Y, -Y, +Z, -Z
            self.force_directions = [
                (1.0, 0.0, 0.0),
                (-1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0),
                (0.0, 0.0, -1.0),
            ]
        else:
            self.force_directions = list(force_directions)
        self.force_direction_names = [
            "+X", "-X", "+Y", "-Y", "+Z", "-Z"
        ][: len(self.force_directions)]

        baseline_obs_dim = (
            self.observation_space.shape[0]
            - (3 if "worldtilt" in self.vec_env.obs_type.split("+") else 0)
        )
        baseline_action_shape = (self.vec_env.num_active_hand_dofs,)
        self.baseline_actor = ActorCritic(
            (baseline_obs_dim,),
            self.state_space.shape,
            baseline_action_shape,
            self.init_noise_std,
            self.model_cfg,
            asymmetric=self.asymmetric,
            use_pcl=self.is_vision,
        ).to(self.device)
        self._load_baseline(self.baseline_checkpoint)
        if initialize_residual_features:
            self._initialize_residual_features_from_baseline()
        self._residual_backbone_frozen = bool(
            freeze_residual_backbone
            and self.actor_critic.backbone is not None
            and self.baseline_actor.backbone is not None
        )
        if self._residual_backbone_frozen:
            self.actor_critic.backbone.load_state_dict(
                self.baseline_actor.backbone.state_dict()
            )
            for parameter in self.actor_critic.backbone.parameters():
                parameter.requires_grad_(False)
            self.actor_critic.backbone.eval()
            print(
                "Initialized residual PointNet from the baseline and froze it"
            )
        self._print_initial_exploration_scale()

        self.angle_to_id = {
            float(angle): idx
            for idx, angle in enumerate(self.vec_env.world_tilt_angles)
        }
        self.storage = ResidualRolloutStorage(
            self.vec_env.num_envs,
            self.num_transitions_per_env,
            self.observation_space.shape,
            self.state_space.shape,
            self.action_space.shape,
            self.device,
            self.sampler,
            per_angle_advantage=per_angle_advantage,
            advantage_eps=advantage_eps,
            advantage_min_samples=advantage_min_samples,
            inactive_angle_ids=(
                [
                    angle_id
                    for angle, angle_id in self.angle_to_id.items()
                    if not self.vec_env.residual_is_active_for_angle(angle)
                ]
                if zero_inactive_angle_advantage
                else []
            ),
        )

    @staticmethod
    def _sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _extract_model_state_dict(payload, checkpoint_kind):
        if not isinstance(payload, dict):
            raise ValueError(
                f"{checkpoint_kind} checkpoint format is invalid"
            )
        for key in ("model_state_dict", "state_dict"):
            state_dict = payload.get(key)
            if isinstance(state_dict, dict):
                return state_dict
        if payload and all(
            isinstance(key, str) and torch.is_tensor(value)
            for key, value in payload.items()
        ):
            return payload
        raise ValueError(
            f"{checkpoint_kind} checkpoint does not contain model weights"
        )

    def _load_baseline(self, path):
        payload = torch.load(path, map_location=self.device)
        state_dict = self._extract_model_state_dict(
            payload, "Baseline"
        )
        self.baseline_actor.load_state_dict(state_dict)
        self.baseline_actor.eval()
        for parameter in self.baseline_actor.parameters():
            parameter.requires_grad_(False)
        print(
            f"Loaded frozen baseline policy from {path} "
            f"(sha256={self.baseline_checkpoint_hash[:12]})"
        )

    def _expand_input_weight(self, source, target):
        if (
            source.ndim != 2
            or target.ndim != 2
            or source.shape[0] != target.shape[0]
            or target.shape[1] != source.shape[1] + 3
        ):
            return None
        split = source.shape[1] - int(self.actor_critic.pc_emb_dim)
        expanded = target.detach().clone()
        expanded[:, :split].copy_(source[:, :split])
        expanded[:, split:split + 3].zero_()
        expanded[:, split + 3:].copy_(source[:, split:])
        return expanded

    def _initialize_residual_features_from_baseline(self):
        """Reuse the pretrained representation while keeping zero output."""
        baseline = self.baseline_actor.state_dict()
        residual = self.actor_critic.state_dict()
        migrated = {}

        for key, target in residual.items():
            source = baseline.get(key)
            if source is None:
                continue
            if key == "log_std":
                # Residual exploration has its own configured scale.
                continue
            if source.shape == target.shape:
                migrated[key] = source
                continue
            if key in ("actor_mean.0.weight", "critic.0.weight"):
                expanded = self._expand_input_weight(source, target)
                if expanded is not None:
                    migrated[key] = expanded

        self.actor_critic.load_state_dict(migrated, strict=False)
        output_layer = self.actor_critic.actor_mean[-1]
        with torch.no_grad():
            output_layer.weight.zero_()
            output_layer.bias.zero_()
        print(
            "Initialized residual actor features and critic from the "
            "baseline; kept the residual output head at zero"
        )

    def _print_initial_exploration_scale(self):
        std = self.actor_critic.log_std.exp().detach()
        if self.vec_env.residual_mode in ("wrist", "hybrid"):
            wrist_std = std[:6]
            translation = (
                wrist_std[:3]
                * self.vec_env.residual_translation_scale
            )
            rotation_deg = torch.rad2deg(
                wrist_std[3:6]
                * self.vec_env.residual_rotation_scale
            )
            print(
                "Initial wrist exploration (1 std, before tilt modulation): "
                f"translation={translation.tolist()}m, "
                f"rotation={rotation_deg.tolist()}deg"
            )
        if self.vec_env.residual_mode in ("finger", "hybrid"):
            finger_std = (
                std[-self.vec_env.num_active_hand_dofs:]
                * self.vec_env.finger_residual_scale
            )
            print(
                "Initial finger exploration (1 std, before tilt modulation): "
                f"mean={finger_std.mean().item():.4f}rad, "
                f"min={finger_std.min().item():.4f}rad, "
                f"max={finger_std.max().item():.4f}rad"
            )

    def _baseline_actions(self, residual_obs, states):
        baseline_obs = self.vec_env.get_baseline_observation(residual_obs)
        with torch.no_grad():
            return self.baseline_actor(
                baseline_obs, states, inference=True
            )

    def run(self):
        if self.is_testing:
            if self.force_stability_test:
                return self._run_force_stability_test()
            return self._run_test()

        rewbuffer = deque(maxlen=max(self.vec_env.num_envs, 1))
        lenbuffer = deque(maxlen=max(self.vec_env.num_envs, 1))
        cur_reward_sum = torch.zeros(
            self.vec_env.num_envs, device=self.device
        )
        cur_episode_length = torch.zeros(
            self.vec_env.num_envs, device=self.device
        )
        env_ids = torch.arange(self.vec_env.num_envs, device=self.device)

        for it in range(
            self.current_learning_iteration, self.num_learning_iterations
        ):
            collection_start = time.time()
            reward_sum = []
            episode_length = []
            ep_infos = []
            residual_action_magnitudes = []
            residual_mean_magnitudes = []
            wrist_translation_magnitudes = []
            finger_delta_magnitudes = []

            for _ in range(self.num_transitions_per_env):
                current_obs = self.vec_env.reset_idx(env_ids)["obs"]
                current_states = self.vec_env.get_state()
                baseline_actions = self._baseline_actions(
                    current_obs, current_states
                )
                # PPO recomputes the graph from stored observations in update().
                # Avoid retaining unnecessary rollout-time activation buffers.
                with torch.no_grad():
                    (
                        residual_actions,
                        actions_log_prob,
                        values,
                        mu,
                        sigma,
                    ) = self.actor_critic(current_obs, current_states)
                self.vec_env.generate_residual_reaching_plan_idx(
                    env_ids,
                    baseline_actions=baseline_actions,
                    residual_actions=residual_actions,
                )
                residual_action_magnitudes.append(
                    residual_actions.abs().mean().item()
                )
                residual_mean_magnitudes.append(mu.abs().mean().item())
                wrist_translation_magnitudes.append(
                    self.vec_env.last_wrist_translation.norm(
                        dim=-1
                    ).mean().item()
                )
                finger_delta_magnitudes.append(
                    self.vec_env.last_finger_delta.abs().mean().item()
                )

                dones = torch.ones(
                    self.vec_env.num_envs, device=self.device
                )
                for step in range(self.vec_env.max_episode_length):
                    env_action = self.vec_env.compute_reference_actions()
                    _, r, _, extras = self.vec_env.step(env_action)
                    if step == self.vec_env.max_episode_length - 2:
                        rewards = r.to(self.device)  # includes binary + Q1
                        rewards = torch.where(
                            self.vec_env.has_hit_table,
                            torch.zeros_like(rewards),
                            rewards,
                        )
                        break

                angle = float(self.vec_env.current_world_tilt)
                self.storage.add_residual_transition(
                    current_obs,
                    current_states,
                    residual_actions,
                    rewards,
                    dones,
                    values,
                    actions_log_prob,
                    mu,
                    sigma,
                    self.angle_to_id[angle],
                )

                cur_reward_sum += rewards
                cur_episode_length += 1
                reward_sum.extend(cur_reward_sum.cpu().tolist())
                episode_length.extend(cur_episode_length.cpu().tolist())
                cur_reward_sum.zero_()
                cur_episode_length.zero_()

            rewbuffer.clear()
            lenbuffer.clear()
            rewbuffer.extend(reward_sum)
            lenbuffer.extend(episode_length)
            collection_time = time.time() - collection_start

            mean_trajectory_length, mean_reward = (
                self.storage.get_statistics()
            )
            current_success_rate = self.vec_env.successes.float().mean().item()
            angle_metrics = self.vec_env.latest_angle_metrics.values()
            current_hit_table_rate = (
                statistics.mean(metric["hit"] for metric in angle_metrics)
                if self.vec_env.latest_angle_metrics
                else self.vec_env.has_hit_table.float().mean().item()
            )
            mean_residual_action = statistics.mean(
                residual_action_magnitudes
            )
            mean_residual_policy_mean = statistics.mean(
                residual_mean_magnitudes
            )
            mean_wrist_translation = statistics.mean(
                wrist_translation_magnitudes
            )
            mean_finger_delta = statistics.mean(finger_delta_magnitudes)

            learning_start = time.time()
            self.storage.compute_returns()
            mean_value_loss, mean_surrogate_loss = self.update()
            residual_head_norm = (
                self.actor_critic.actor_mean[-1].weight.norm().item()
            )
            self.storage.clear()
            learn_time = time.time() - learning_start
            self.current_learning_iteration = it + 1

            if self.print_log:
                num_learning_iterations = self.num_learning_iterations
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(
                    os.path.join(self.log_dir, f"model_{it}.pt")
                )

        self.save(
            os.path.join(
                self.log_dir, f"model_{self.num_learning_iterations}.pt"
            )
        )

    def log(self, locs, width=80, pad=35):
        super().log(locs, width=width, pad=pad)
        self.writer.add_scalar(
            "Residual/raw_action_abs_mean",
            locs["mean_residual_action"],
            locs["it"],
        )
        self.writer.add_scalar(
            "Residual/policy_mean_abs",
            locs["mean_residual_policy_mean"],
            locs["it"],
        )
        self.writer.add_scalar(
            "Residual/output_head_weight_norm",
            locs["residual_head_norm"],
            locs["it"],
        )
        self.writer.add_scalar(
            "Residual/wrist_translation_norm_m",
            locs["mean_wrist_translation"],
            locs["it"],
        )
        self.writer.add_scalar(
            "Residual/finger_delta_abs_rad",
            locs["mean_finger_delta"],
            locs["it"],
        )
        print(
            "Residual magnitude: "
            f"sampled={locs['mean_residual_action']:.4f}, "
            f"mean={locs['mean_residual_policy_mean']:.4f}, "
            f"head_norm={locs['residual_head_norm']:.4f}, "
            f"wrist={locs['mean_wrist_translation']:.4f}m, "
            f"finger={locs['mean_finger_delta']:.4f}rad"
        )

    def update(self):
        """Run every configured epoch with a fresh minibatch iterator."""
        if self._residual_backbone_frozen:
            self.actor_critic.backbone.eval()
        configured_epochs = self.num_learning_epochs
        self.num_learning_epochs = 1
        value_loss = 0.0
        surrogate_loss = 0.0
        try:
            for _ in range(configured_epochs):
                epoch_value_loss, epoch_surrogate_loss = super().update()
                value_loss += epoch_value_loss
                surrogate_loss += epoch_surrogate_loss
        finally:
            self.num_learning_epochs = configured_epochs
        return (
            value_loss / configured_epochs,
            surrogate_loss / configured_epochs,
        )

    def _run_test(self):
        env_ids = torch.arange(self.vec_env.num_envs, device=self.device)
        for round_idx in range(10):
            obs = self.vec_env.reset_idx(env_ids)["obs"]
            states = self.vec_env.get_state()
            baseline_actions = self._baseline_actions(obs, states)
            residual_actions = self.actor_critic(
                obs, states, inference=True
            )
            self.vec_env.generate_residual_reaching_plan_idx(
                env_ids, baseline_actions, residual_actions
            )
            for step in range(self.vec_env.max_episode_length):
                env_action = self.vec_env.compute_reference_actions()
                self.vec_env.step(env_action)
                if step == self.vec_env.max_episode_length - 2:
                    effective_success = torch.where(
                        self.vec_env.has_hit_table,
                        torch.zeros_like(self.vec_env.successes),
                        self.vec_env.successes,
                    )
                    success = effective_success.float().mean().item()
                    print(
                        f"Residual test {round_idx + 1}/10: "
                        f"tilt={self.vec_env.current_world_tilt:g}deg, "
                        f"success={success:.3f}"
                    )
                    break

    def _run_force_stability_test(self):
        """Test grasp stability under 6 directional external forces.

        For each (round, direction):
          1. reset all envs and rollout a full grasp episode (same as _run_test)
          2. identify successful envs
          3. apply velocity perturbation (simulating force) for K steps
          4. check stability: object still lifted & displacement bounded

        No snapshot/restore — each direction gets a fresh grasp episode so
        the environment's internal state is never corrupted.
        """
        env = self.vec_env
        device = self.device
        env_ids = torch.arange(env.num_envs, device=device)
        import sys
        gymtorch = sys.modules.get("isaacgym.gymtorch") or __import__(
            "isaacgym.gymtorch", fromlist=["gymtorch"]
        )
        num_dirs = len(self.force_directions)
        per_dir_stable = [0] * num_dirs
        per_dir_total = [0] * num_dirs
        per_dir_round_rates = [[] for _ in range(num_dirs)]  # for std calc

        was_training = self.actor_critic.training
        self.actor_critic.eval()

        # Force vectors [num_dirs, 3] — force_magnitude is now ACCELERATION (m/s^2)
        accel_vectors = torch.tensor(
            self.force_directions,
            dtype=torch.float32,
            device=device,
        ) * self.force_magnitude

        # F = m * a, used for apply_external_force
        object_mass = float(getattr(self, "force_object_mass", 0.5))

        total_episodes = self.force_test_rounds * num_dirs
        print(
            f"\n{'=' * 70}\n"
            f"Force stability test: "
            f"{self.force_test_rounds} rounds x {num_dirs} dirs = "
            f"{total_episodes} episodes, "
            f"accel={self.force_magnitude}m/s^2, "
            f"force={self.force_magnitude * object_mass}N, "
            f"steps={self.force_test_steps}, "
            f"num_envs={env.num_envs}, "
            f"mass={object_mass}kg\n"
            f"{'=' * 70}"
        )

        ep_idx = 0
        with torch.no_grad():
            for round_idx in range(self.force_test_rounds):
                for dir_idx in range(num_dirs):
                    ep_idx += 1
                    dir_name = self.force_direction_names[dir_idx]

                    # === Phase 1: reset + rollout (identical to _run_test) ===
                    obs = env.reset_idx(env_ids)["obs"]
                    tilt_str = (
                        f"{env.current_world_tilt:g}deg"
                        if env.current_world_tilt is not None
                        else "N/A"
                    )
                    print(
                        f"\n[{ep_idx}/{total_episodes}] "
                        f"Round {round_idx + 1}/{self.force_test_rounds} "
                        f"dir={dir_name}, tilt={tilt_str}"
                    )
                    if not env.headless:
                        env.render()
                    states = env.get_state()
                    baseline_actions = self._baseline_actions(obs, states)
                    residual_actions = self.actor_critic(
                        obs, states, inference=True
                    )
                    env.generate_residual_reaching_plan_idx(
                        env_ids, baseline_actions, residual_actions
                    )
                    for step in range(env.max_episode_length):
                        env_action = env.compute_reference_actions()
                        env.step(env_action)

                    # === Phase 2: identify successful envs ===
                    success_mask = torch.where(
                        env.has_hit_table,
                        torch.zeros_like(
                            env.successes, dtype=torch.bool
                        ),
                        env.successes > 0.5,
                    )
                    num_success = int(success_mask.sum().item())
                    grasped_object_pos = env.object_pos.clone()
                    table_h = env.table_heights.clone()
                    print(
                        f"  Grasp: success={num_success}/{env.num_envs}"
                    )

                    if num_success == 0:
                        print(f"  {dir_name}: skipped (no success)")
                        continue

                    # === Phase 3: apply force for K steps ===
                    # Freeze all joint targets (arm + hand) to maintain grasp pose.
                    # PD controller (stiffness=600 for fingers) holds the pose but
                    # allows external force to push fingers — not rigidly locked.
                    saved_max_len = env.max_episode_length
                    env.max_episode_length = (
                        int(env.progress_buf.max().item())
                        + self.force_test_steps
                        + 10
                    )
                    env.reset_buf[:] = 0

                    if not env.headless:
                        env.render()

                    # Snapshot ALL robot joint targets — frozen during force test
                    locked_targets = env.cur_targets[:, env.robot_dof_indices].clone()
                    env.prev_targets[:, env.robot_dof_indices] = locked_targets

                    # Temporarily reduce finger PD damping so fingers respond
                    # elastically to external force, but keep stiffness to
                    # maintain grasp force.
                    finger_stiffness_scale = float(
                        getattr(self, "finger_stiffness_scale", 1.0)
                    )
                    finger_damping_scale = float(
                        getattr(self, "finger_damping_scale", 0.1)
                    )
                    hand_dof_indices = env.hand_dof_indices
                    if isinstance(hand_dof_indices, list):
                        hand_dof_indices = torch.tensor(
                            hand_dof_indices, dtype=torch.long, device=device
                        )
                    # Get robot actor handle and save original dof props
                    # Robot is the first actor created in each env (index 0)
                    robot_handle = env.gym.get_actor_handle(env.envs[0], 0)
                    saved_dof_props = env.gym.get_actor_dof_properties(
                        env.envs[0], robot_handle
                    ).copy()
                    # Debug: print original values
                    first_hand_idx = int(hand_dof_indices[0])
                    print(
                        f"  Original hand dof[{first_hand_idx}]: "
                        f"stiffness={saved_dof_props[first_hand_idx]['stiffness']:.1f}, "
                        f"damping={saved_dof_props[first_hand_idx]['damping']:.1f}"
                    )
                    # Apply reduced stiffness/damping to all envs
                    for env_ptr in env.envs:
                        rh = env.gym.get_actor_handle(env_ptr, 0)
                        props = env.gym.get_actor_dof_properties(env_ptr, rh).copy()
                        for idx in hand_dof_indices:
                            props[int(idx)]["stiffness"] = saved_dof_props[int(idx)]["stiffness"] * finger_stiffness_scale
                            props[int(idx)]["damping"] = saved_dof_props[int(idx)]["damping"] * finger_damping_scale
                        env.gym.set_actor_dof_properties(env_ptr, rh, props)
                    # Verify the change took effect
                    verify_props = env.gym.get_actor_dof_properties(
                        env.envs[0], robot_handle
                    )
                    print(
                        f"  After set hand dof[{first_hand_idx}]: "
                        f"stiffness={verify_props[first_hand_idx]['stiffness']:.1f}, "
                        f"damping={verify_props[first_hand_idx]['damping']:.1f}"
                    )

                    # Apply external force via apply_rigid_body_force_tensors.
                    from isaacgym import gymapi
                    accel = accel_vectors[dir_idx]  # [3] m/s^2
                    applied_force = accel * object_mass  # [3] Newtons

                    # Find object's root body local index by matching position.
                    obj_body_local_idx = 0
                    obj_pos_0 = env.object_pos[0]
                    for b_idx in range(env.num_bodies):
                        body_pos = env.rigid_body_states[0, b_idx, :3]
                        if torch.allclose(body_pos, obj_pos_0, atol=0.01):
                            obj_body_local_idx = b_idx
                            break
                    print(
                        f"  Force: body_idx={obj_body_local_idx}, "
                        f"force={applied_force.tolist()}, "
                        f"obj_pos={obj_pos_0.tolist()}"
                    )

                    # Record object pos before force for displacement check
                    obj_pos_before = env.root_state_tensor[
                        env.object_indices, 0:3
                    ].clone()

                    rb_forces = torch.zeros(
                        (env.num_envs, env.num_bodies, 3),
                        dtype=torch.float32,
                        device=device,
                    )
                    rb_forces[:, obj_body_local_idx, :] = applied_force.unsqueeze(0)

                    for step_k in range(self.force_test_steps):
                        env.reset_buf[:] = 0

                        # Physics loop with frozen targets (no policy action)
                        for t_ in range(env.decimation):
                            env.gym.apply_rigid_body_force_tensors(
                                env.sim,
                                gymtorch.unwrap_tensor(rb_forces),
                                None,
                                gymapi.ENV_SPACE,
                            )
                            env.gym.set_dof_position_target_tensor(
                                env.sim,
                                gymtorch.unwrap_tensor(env.cur_targets),
                            )
                            if env.force_render:
                                env.render()
                            env.gym.simulate(env.sim)
                            if env.device == "cpu":
                                env.gym.fetch_results(env.sim, True)

                        # Clamp object velocity to prevent PhysX explosion
                        obj_vel = env.root_state_tensor[env.object_indices, 7:10]
                        vel_mag = torch.norm(obj_vel, dim=-1, keepdim=True)
                        max_vel = 20.0  # m/s
                        scale_factor = torch.where(
                            vel_mag > max_vel,
                            max_vel / (vel_mag + 1e-6),
                            torch.ones_like(vel_mag),
                        )
                        env.root_state_tensor[env.object_indices, 7:10] = obj_vel * scale_factor

                        # Refresh after physics
                        env.gym.refresh_actor_root_state_tensor(env.sim)
                        env.gym.refresh_dof_state_tensor(env.sim)
                        env.gym.refresh_rigid_body_state_tensor(env.sim)
                        env.progress_buf += 1
                        env.gym.refresh_rigid_body_state_tensor(env.sim)
                        env.gym.refresh_rigid_body_state_tensor(env.sim)
                        env.progress_buf += 1
                        # Debug: print displacement at step 1, 15, 30
                        if step_k in (0, 14, 29):
                            cur_pos = env.root_state_tensor[
                                env.object_indices, 0:3
                            ]
                            disp = torch.norm(
                                cur_pos - obj_pos_before, dim=-1
                            ).mean().item()
                            cur_vel = env.root_state_tensor[
                                env.object_indices, 7:10
                            ].abs().mean().item()
                            print(
                                f"    step {step_k+1}: "
                                f"disp={disp:.4f}m, "
                                f"obj_vel={cur_vel:.4f}, "
                                f"obj_z={cur_pos[0, 2].item():.4f}"
                            )

                    env.max_episode_length = saved_max_len

                    # === Phase 4: stability check ===
                    env.gym.refresh_actor_root_state_tensor(env.sim)
                    object_pos_after = env.root_state_tensor[
                        env.object_indices, 0:3
                    ]
                    still_lifted = (
                        object_pos_after[:, 2]
                        > (table_h + self.force_height_threshold)
                    )
                    displacement = torch.norm(
                        object_pos_after - grasped_object_pos, dim=-1
                    )
                    small_displacement = (
                        displacement < self.force_displacement_threshold
                    )
                    stable = still_lifted & small_displacement

                    stable_in_success = int(
                        (stable & success_mask).sum().item()
                    )
                    per_dir_stable[dir_idx] += stable_in_success
                    per_dir_total[dir_idx] += num_success
                    dir_rate = stable_in_success / max(num_success, 1)
                    per_dir_round_rates[dir_idx].append(dir_rate)
                    print(
                        f"  {dir_name}: "
                        f"{stable_in_success}/{num_success} = {dir_rate:.3f}"
                    )

        if was_training:
            self.actor_critic.train()

        # === Final summary with mean ± std ===
        import statistics as stats_mod
        actual_force = self.force_magnitude * object_mass
        print(f"\n{'=' * 70}")
        print(
            f"Force stability summary:\n"
            f"  accel={self.force_magnitude:.1f} m/s^2, "
            f"mass={object_mass:.2f} kg, "
            f"force={actual_force:.1f} N\n"
            f"  steps={self.force_test_steps}, "
            f"rounds={self.force_test_rounds}"
        )
        all_rates = []
        for dir_idx in range(num_dirs):
            total = per_dir_total[dir_idx]
            stable = per_dir_stable[dir_idx]
            rate = stable / max(total, 1)
            round_rates = per_dir_round_rates[dir_idx]
            if len(round_rates) > 1:
                mean_r = stats_mod.mean(round_rates)
                std_r = stats_mod.stdev(round_rates)
                print(
                    f"  {self.force_direction_names[dir_idx]}: "
                    f"{stable}/{total} = {rate:.3f}  "
                    f"({mean_r:.3f} ± {std_r:.3f})"
                )
            else:
                print(
                    f"  {self.force_direction_names[dir_idx]}: "
                    f"{stable}/{total} = {rate:.3f}"
                )
            all_rates.extend(round_rates)
        all_total = sum(per_dir_total)
        all_stable = sum(per_dir_stable)
        avg_rate = all_stable / max(all_total, 1)
        if len(all_rates) > 1:
            avg_mean = stats_mod.mean(all_rates)
            avg_std = stats_mod.stdev(all_rates)
            print(
                f"  Average: {all_stable}/{all_total} = {avg_rate:.3f}  "
                f"({avg_mean:.3f} ± {avg_std:.3f})"
            )
        else:
            print(f"  Average: {all_stable}/{all_total} = {avg_rate:.3f}")
        print(f"{'=' * 70}\n")

    def evaluate_initial_policy(self, rounds=1):
        """Evaluate deterministic zero-mean residuals before optimization."""
        env_ids = torch.arange(self.vec_env.num_envs, device=self.device)
        evaluations = max(int(rounds), 0) * len(
            self.vec_env.world_tilt_angles
        )
        if evaluations == 0:
            return

        was_training = self.actor_critic.training
        self.actor_critic.eval()
        with torch.no_grad():
            for eval_idx in range(evaluations):
                obs = self.vec_env.reset_idx(env_ids)["obs"]
                states = self.vec_env.get_state()
                baseline_actions = self._baseline_actions(obs, states)
                residual_actions = self.actor_critic(
                    obs, states, inference=True
                )
                self.vec_env.generate_residual_reaching_plan_idx(
                    env_ids, baseline_actions, residual_actions
                )
                for step in range(self.vec_env.max_episode_length):
                    env_action = self.vec_env.compute_reference_actions()
                    self.vec_env.step(env_action)
                    if step == self.vec_env.max_episode_length - 2:
                        effective_success = torch.where(
                            self.vec_env.has_hit_table,
                            torch.zeros_like(self.vec_env.successes),
                            self.vec_env.successes,
                        )
                        print(
                            "Initial residual eval "
                            f"{eval_idx + 1}/{evaluations}: "
                            f"tilt={self.vec_env.current_world_tilt:g}deg, "
                            "residual_mean="
                            f"{residual_actions.abs().mean().item():.6f}, "
                            "success="
                            f"{effective_success.float().mean().item():.3f}"
                        )
                        break
        if was_training:
            self.actor_critic.train()

    def load_residual(self, path, resume=False):
        payload = torch.load(path, map_location=self.device)
        state_dict = self._extract_model_state_dict(
            payload, "Residual"
        )
        checkpoint_data = payload if state_dict is not payload else {}
        saved_hash = checkpoint_data.get("baseline_checkpoint_hash")
        if saved_hash and saved_hash != self.baseline_checkpoint_hash:
            raise ValueError(
                "Residual checkpoint was trained with a different baseline"
            )
        saved_metadata = checkpoint_data.get("residual_metadata", {})
        compatibility_keys = (
            "mode",
            "action_dim",
            "frame",
            "scope",
            "pose_composition",
            "translation_scale",
            "rotation_scale_deg",
            "finger_alpha",
            "finger_min_ratio",
            "finger_max_ratio",
            "tilt_modulation",
            "wrist_tilt_modulation",
            "finger_tilt_modulation",
            "pointcloud_frame",
        )
        for key in compatibility_keys:
            saved_value = saved_metadata.get(key)
            current_value = self.residual_metadata.get(key)
            if saved_value is not None and saved_value != current_value:
                raise ValueError(
                    f"Residual checkpoint {key}={saved_value!r}, "
                    f"current configuration uses {current_value!r}"
                )
        self.actor_critic.load_state_dict(state_dict)
        if resume:
            if not (
                "optimizer_state_dict" in checkpoint_data
                and "iteration" in checkpoint_data
            ):
                raise ValueError(
                    "resume=True requires a full residual checkpoint with "
                    "optimizer_state_dict and iteration"
                )
            self.optimizer.load_state_dict(
                checkpoint_data["optimizer_state_dict"]
            )
            self.current_learning_iteration = int(
                checkpoint_data["iteration"]
            )
            self.tot_timesteps = int(
                checkpoint_data.get("tot_timesteps", 0)
            )
            self.tot_time = float(checkpoint_data.get("tot_time", 0.0))
        else:
            self.current_learning_iteration = 0
        print(f"Loaded residual checkpoint from {path}")

    def save(self, path):
        torch.save(
            {
                "checkpoint_version": self.CHECKPOINT_VERSION,
                "model_state_dict": self.actor_critic.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "iteration": self.current_learning_iteration,
                "tot_timesteps": self.tot_timesteps,
                "tot_time": self.tot_time,
                "baseline_checkpoint": self.baseline_checkpoint,
                "baseline_checkpoint_hash": self.baseline_checkpoint_hash,
                "residual_metadata": self.residual_metadata,
            },
            path,
        )
