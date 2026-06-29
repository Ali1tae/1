"""Hand-only RL environment with a simulation-wide tilted table and gravity."""

import math
import os
import random

import numpy as np
import torch

from isaacgym import gymapi, gymtorch
from isaacgymenvs.utils.torch_jit_utils import (
    quat_apply,
    quat_conjugate,
    quat_from_angle_axis,
    quat_mul,
    torch_rand_float,
)

from new6test.hand_only_grasp_6test import HandOnlyGrasp


class TiltedHandOnlyGrasp(HandOnlyGrasp):
    """Sample one world tilt for the complete vectorized rollout.

    Isaac Gym gravity is configured per simulation, not per environment. PPO
    resets every environment together, so changing the shared angle at the
    reset boundary gives mixed-angle training without rebuilding the sim.
    """

    def init_configs(self, cfg):
        env_cfg = cfg["env"]
        self.world_tilt_angles = [
            float(angle) for angle in env_cfg.get("worldTiltAngles", [0.0])
        ]
        if not self.world_tilt_angles:
            raise ValueError("task.env.worldTiltAngles must not be empty")

        axis = torch.tensor(
            env_cfg.get("worldTiltAxis", [0.0, 1.0, 0.0]), dtype=torch.float32
        )
        axis_norm = torch.linalg.vector_norm(axis)
        if axis_norm < 1e-8:
            raise ValueError("task.env.worldTiltAxis must be non-zero")
        self.world_tilt_axis_cpu = axis / axis_norm

        self.world_tilt_sampling = env_cfg.get("worldTiltSampling", "random")
        if self.world_tilt_sampling not in ("random", "cycle"):
            raise ValueError(
                "task.env.worldTiltSampling must be 'random' or 'cycle'"
            )
        self.world_tilt_log_interval = int(
            env_cfg.get("worldTiltLogInterval", 100)
        )
        self.world_tilt_pointcloud_frame = env_cfg.get(
            "worldTiltPointCloudFrame", "table"
        )
        if self.world_tilt_pointcloud_frame not in (
            "world", "table", "object"
        ):
            raise ValueError(
                "task.env.worldTiltPointCloudFrame must be "
                "'world', 'table', or 'object'"
            )
        self._tilt_cycle_index = 0
        self._tilt_reset_count = 0
        self.current_world_tilt = None
        self._angle_success_sum = {
            angle: 0.0 for angle in self.world_tilt_angles
        }
        self._angle_success_count = {
            angle: 0 for angle in self.world_tilt_angles
        }
        self._angle_hit_sum = {
            angle: 0.0 for angle in self.world_tilt_angles
        }
        self._angle_clearance_sum = {
            angle: 0.0 for angle in self.world_tilt_angles
        }
        self.latest_angle_metrics = {}

        # Q1 metric: force closure quality
        self.q1_enabled = env_cfg.get("q1Enabled", False)
        self.q1_reward_scale = env_cfg.get("q1RewardScale", 1.0)
        self.q1_vertical_only = env_cfg.get("q1VerticalOnly", False)
        self._q1_obj_surf_pts = {}
        self._q1_env_obj_pts = None
        self._q1_env_obj_norms = None
        self._num_q1_obj_points = 256

        # Collision coverage reward
        self.collision_enabled = env_cfg.get("collisionEnabled", False)
        self.collision_reward_scale = env_cfg.get("collisionRewardScale", 1.0)
        self.collision_force_threshold = env_cfg.get("collisionForceThreshold", 0.03)

        super().init_configs(cfg)

    def _create_ground_plane(self):
        # A horizontal infinite plane would intersect a tilted table.
        return None

    def _prepare_table_asset(self):
        """Load one rotatable actor with the original table+mat geometry.

        The actor origin is the support-surface pivot, so every angle uses the
        exact same collision geometry and rotates around the same point.
        """
        self.table_thickness = 0.3
        self.table_heights = torch.full(
            (self.num_envs,),
            float(self.cfg["env"]["tableHeightRange"][0]),
            dtype=torch.float,
            device=self.device,
        )

        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.disable_gravity = True
        asset_options.collapse_fixed_joints = True
        table_asset = self.gym.load_asset(
            self.sim,
            os.path.join(os.path.dirname(__file__), "assets"),
            "tilted_table.urdf",
            asset_options,
        )
        if table_asset is None:
            raise RuntimeError("Failed to load new_RotRL tilted table asset")
        # tasks/grasp.py reserves one table shape in each aggregate. This
        # compound actor has a second shape for the mat.
        self.num_object_shapes += 1

        table_start_pose = gymapi.Transform()
        table_start_pose.p = gymapi.Vec3(
            0.51,
            -0.075,
            self.table_heights[0].item(),
        )
        table_start_poses = [table_start_pose] * self.num_envs
        return (
            table_asset,
            table_start_poses,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    def _sample_world_tilt(self):
        if len(self.world_tilt_angles) == 1:
            return self.world_tilt_angles[0]
        if self.world_tilt_sampling == "cycle":
            angle = self.world_tilt_angles[
                self._tilt_cycle_index % len(self.world_tilt_angles)
            ]
            self._tilt_cycle_index += 1
            return angle
        return random.choice(self.world_tilt_angles)

    def _axis_angle_quat(self, angle_deg):
        angle = torch.tensor(
            math.radians(angle_deg), dtype=torch.float32, device=self.device
        )
        axis = self.world_tilt_axis_cpu.to(self.device)
        return quat_from_angle_axis(angle.view(1), axis.view(1, 3))[0]

    def _set_shared_world_tilt(self, angle_deg):
        self.current_world_tilt = float(angle_deg)
        self.world_tilt_quat = self._axis_angle_quat(angle_deg)
        self.world_tilt_quat_inv = quat_conjugate(self.world_tilt_quat)
        self.table_normal = quat_apply(
            self.world_tilt_quat.view(1, 4),
            torch.tensor(
                [[0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=self.device,
            ),
        )[0]

        self.sim_params.gravity = gymapi.Vec3(
            float(-9.81 * self.table_normal[0]),
            float(-9.81 * self.table_normal[1]),
            float(-9.81 * self.table_normal[2]),
        )
        self.gym.set_sim_params(self.sim, self.sim_params)

    def _sample_local_object_poses(self, env_ids):
        count = len(env_ids)
        reset_range = self.reset_position_range
        samples = reset_range[:, 0] + (
            reset_range[:, 1] - reset_range[:, 0]
        ) * torch.rand(count, 3, device=self.device)

        canonical_top = self.canonical_table_top[env_ids]
        local_offset = samples.clone()
        local_offset[:, 0] -= canonical_top[:, 0]
        local_offset[:, 1] -= canonical_top[:, 1]
        # resetPositionRange Z is defined as height above the tabletop.

        world_quat = self.world_tilt_quat.view(1, 4).expand(count, -1)
        world_pos = canonical_top + quat_apply(world_quat, local_offset)

        rand_axis = np.random.randn(count, 3)
        if self.reset_random_rot == "z":
            rand_axis[:] = np.array([0.0, 0.0, 1.0])
        rand_axis /= np.linalg.norm(rand_axis, axis=1, keepdims=True)
        rand_axis = torch.tensor(
            rand_axis, dtype=torch.float32, device=self.device
        )
        rand_angle = torch_rand_float(
            -math.pi, math.pi, (count, 1), device=self.device
        ).squeeze(-1)
        if self.reset_random_rot == "fixed":
            rand_angle.zero_()
        local_quat = quat_from_angle_axis(rand_angle, rand_axis)
        object_quat = quat_mul(world_quat, local_quat)

        object_pose = torch.cat([world_pos, object_quat], dim=-1)
        return object_pose

    def _prepare_tilted_reset(self, env_ids):
        count = len(env_ids)
        world_quat = self.world_tilt_quat.view(1, 4).expand(count, -1)
        normal = self.table_normal.view(1, 3)

        table_pivot = self.canonical_table_top[env_ids]
        self.root_state_tensor[self.table_indices[env_ids], 0:3] = table_pivot
        self.root_state_tensor[self.table_indices[env_ids], 3:7] = world_quat
        self.root_state_tensor[self.table_indices[env_ids], 7:13] = 0.0

        # Grasp.reset_idx assumes the actor origin is half a table thickness
        # below the surface. Offset its synthetic height so it writes our
        # surface-pivot Z back unchanged.
        effective_height = table_pivot[:, 2] + self.table_thickness * 0.5
        self.table_height_range = torch.stack(
            [effective_height.min(), effective_height.max()]
        )

        return self._sample_local_object_poses(env_ids)

    def reset_idx(self, env_ids, object_init_pose=None, **kwargs):
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        all_envs = (
            env_ids.numel() == self.num_envs
            and torch.equal(
                torch.sort(env_ids).values,
                torch.arange(self.num_envs, device=self.device),
            )
        )

        if (
            all_envs
            and self.current_world_tilt is not None
            and hasattr(self, "successes")
        ):
            previous_angle = self.current_world_tilt
            self._angle_success_sum[previous_angle] += (
                self.successes.float().mean().item()
            )
            self._angle_success_count[previous_angle] += 1
            self._angle_hit_sum[previous_angle] += (
                self.has_hit_table.float().mean().item()
            )
            self._angle_clearance_sum[previous_angle] += (
                self.episode_min_hand_table_clearance.mean().item()
            )

        if self.current_world_tilt is None or all_envs:
            self._set_shared_world_tilt(self._sample_world_tilt())
        elif object_init_pose is None:
            # Partial resets must remain in the currently active shared world.
            pass

        object_init_pose = self._prepare_tilted_reset(env_ids)
        result = super().reset_idx(
            env_ids, object_init_pose=object_init_pose, **kwargs
        )
        # The parent reset used a synthetic height only to place the compound
        # actor root at the surface pivot. Keep the public height semantic equal
        # to the actual support surface afterward.
        self.table_heights[env_ids] = self.canonical_table_top[env_ids, 2]
        self.episode_min_hand_table_clearance[env_ids] = torch.inf

        self._tilt_reset_count += 1
        if (
            self.world_tilt_log_interval > 0
            and (
                self._tilt_reset_count == 1
                or self._tilt_reset_count % self.world_tilt_log_interval == 0
            )
        ):
            print(
                f"World tilt reset {self._tilt_reset_count}: "
                f"{self.current_world_tilt:+.2f}deg, "
                f"normal={self.table_normal.tolist()}"
            )
            summaries = []
            for angle in self.world_tilt_angles:
                count = self._angle_success_count[angle]
                if count:
                    mean_success = self._angle_success_sum[angle] / count
                    mean_hit = self._angle_hit_sum[angle] / count
                    mean_clearance = (
                        self._angle_clearance_sum[angle] / count
                    )
                    summaries.append(
                        f"{angle:g}deg success={mean_success:.3f}, "
                        f"hit={mean_hit:.3f}, "
                        f"min_clearance={mean_clearance:.4f}m ({count})"
                    )
            if summaries:
                print("Per-angle rollout success: " + ", ".join(summaries))
        return result

    def _world_points_to_table_frame(self, points):
        shape = points.shape
        flat = points.reshape(self.num_envs, -1, 3)
        pivot = self.canonical_table_top.unsqueeze(1)
        inv_quat = self.world_tilt_quat_inv.view(1, 1, 4).expand(
            self.num_envs, flat.shape[1], -1
        )
        local = quat_apply(inv_quat, flat - pivot) + pivot
        return local.reshape(shape)

    def compute_reward(self):
        object_pos = self._world_points_to_table_frame(self.object_pos)
        palm_pos = self._world_points_to_table_frame(self.palm_center_pos)
        fingertip_pos = self._world_points_to_table_frame(self.fingertip_pos)

        object_init_states = self.object_init_states.clone()
        object_init_states[:, 0:3] = self._world_points_to_table_frame(
            object_init_states[:, 0:3]
        )
        canonical_table_heights = self.canonical_table_top[:, 2]
        hand_points = torch.cat(
            [palm_pos.unsqueeze(1), fingertip_pos], dim=1
        )
        min_hand_table_clearance = (
            hand_points[..., 2] - canonical_table_heights.unsqueeze(1)
        ).min(dim=1).values
        self.episode_min_hand_table_clearance = torch.minimum(
            self.episode_min_hand_table_clearance,
            min_hand_table_clearance,
        )

        (
            self.rew_buf[:],
            self.reset_buf[:],
            self.progress_buf[:],
            self.successes[:],
            self.current_successes[:],
            self.has_hit_table[:],
            reward_info,
        ) = self.reward_function(
            reset_buf=self.reset_buf,
            progress_buf=self.progress_buf,
            successes=self.successes,
            current_successes=self.current_successes,
            has_hit_table=self.has_hit_table,
            max_episode_length=self.max_episode_length,
            table_heights=canonical_table_heights,
            object_pos=object_pos,
            palm_pos=palm_pos,
            fingertip_pos=fingertip_pos,
            num_fingers=self.num_fingers,
            object_init_states=object_init_states,
            end_effector_pose=self.rigid_body_states.view(-1, 13)[
                self.eef_idx, 0:7
            ],
            hand_qpos=self.robot_dof_pos[:, self.active_hand_dof_indices],
        )

        reward_info["world_tilt_deg"] = torch.full(
            (self.num_envs,),
            self.current_world_tilt,
            device=self.device,
        )
        reward_info["min_hand_table_clearance"] = min_hand_table_clearance
        self.extras.update(reward_info)
        self.extras["successes"] = self.successes
        self.extras["current_successes"] = self.current_successes
        self.extras["has_hit_table"] = self.has_hit_table

        # Reward formula: success + Q1 * q1_rate + collision * collision_rate
        self.rew_buf[:] = self.successes.float()

        if self.q1_enabled and self._q1_env_obj_pts is not None:
            q1 = self._compute_q1()
            self.extras["q1"] = q1
            self.rew_buf += q1 * self.q1_reward_scale

        if self.collision_enabled:
            collision_ratio = self._compute_collision_ratio()
            self.extras["collision_ratio"] = collision_ratio
            self.rew_buf += collision_ratio * self.collision_reward_scale

        if torch.all(self.progress_buf == self.max_episode_length - 1):
            self.latest_angle_metrics[self.current_world_tilt] = {
                "success": self.successes.float().mean().item(),
                "hit": self.has_hit_table.float().mean().item(),
                "min_clearance": (
                    self.episode_min_hand_table_clearance.mean().item()
                ),
            }

    def compute_required_observations(self, obs_buf, obs_type, num_obs):
        if "worldtilt" not in obs_type:
            return super().compute_required_observations(
                obs_buf, obs_type, num_obs
            )

        base_obs_type = "+".join(
            part for part in obs_type.split("+") if part != "worldtilt"
        )
        base_num_obs = num_obs - 3

        # ActorCritic assumes objpcl occupies the final points_per_object*3
        # values. Keep that invariant by inserting worldtilt immediately before
        # the point cloud rather than appending it after the point cloud.
        if "objpcl" in base_obs_type:
            pcl_dim = self.points_per_object * 3
            state_dim = base_num_obs - pcl_dim
            temporary = torch.empty(
                (self.num_envs, base_num_obs),
                dtype=obs_buf.dtype,
                device=obs_buf.device,
            )
            super().compute_required_observations(
                temporary, base_obs_type, base_num_obs
            )
            if self.world_tilt_pointcloud_frame == "object":
                temporary[:, state_dim:] = self.obj_pcl_buf.reshape(
                    self.num_envs, -1
                )
            elif self.world_tilt_pointcloud_frame == "table":
                world_pcl = temporary[:, state_dim:].reshape(
                    self.num_envs, self.points_per_object, 3
                )
                temporary[:, state_dim:] = (
                    self._world_points_to_table_frame(world_pcl).reshape(
                        self.num_envs, -1
                    )
                )
            obs_buf[:, :state_dim] = temporary[:, :state_dim]
            obs_buf[:, state_dim:state_dim + 3] = self.table_normal
            obs_buf[:, state_dim + 3:] = temporary[:, state_dim:]
        else:
            super().compute_required_observations(
                obs_buf[:, :-3], base_obs_type, base_num_obs
            )
            obs_buf[:, -3:] = self.table_normal

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        canonical_center = self.table_start_pos.clone()
        self.canonical_table_top = canonical_center.clone()
        # table_heights denotes the actual support surface. In the realistic
        # scene this is the top of the mat, not the top of the box below it.
        self.canonical_table_top[:, 2] = self.table_heights
        self.episode_min_hand_table_clearance = torch.full(
            (self.num_envs,), torch.inf, device=self.device
        )

        # ================ Q1 metric initialization ================
        if self.q1_enabled or self.collision_enabled:
            self._init_q1_contact_and_surfaces()

    # ======================== Q1 Metric ========================

    Q1_CONTACT_BODY_NAMES = [
        'rh_palm',
        'rh_ffproximal', 'rh_ffmiddle', 'rh_ffdistal',
        'rh_mfproximal', 'rh_mfmiddle', 'rh_mfdistal',
        'rh_rfproximal', 'rh_rfmiddle', 'rh_rfdistal',
        'rh_lfproximal', 'rh_lfmiddle', 'rh_lfdistal',
        'rh_thproximal', 'rh_thmiddle', 'rh_thdistal',
        'rh_ffknuckle', 'rh_mfknuckle', 'rh_rfknuckle',
        'rh_lfknuckle', 'rh_lfmetacarpal', 'rh_thbase',
    ]

    def _init_q1_contact_and_surfaces(self):
        """Wrap contact tensor, get body indices from parent's cached dict, load object surface points."""
        _cf = self.gym.acquire_net_contact_force_tensor(self.sim)
        self.q1_cf_tensor = gymtorch.wrap_tensor(_cf).view(self.num_envs, -1, 3)

        self.q1_contact_body_indices = torch.tensor(
            [self._robot_body_dict[name] for name in self.Q1_CONTACT_BODY_NAMES],
            dtype=torch.long, device=self.device
        )
        print(f"[Q1] Contact body indices: {self.q1_contact_body_indices.tolist()}")

        self._init_q1_object_surfaces()

    def post_physics_step(self):
        self.progress_buf += 1
        self.randomize_buf += 1
        if self.q1_enabled or self.collision_enabled:
            self.gym.refresh_net_contact_force_tensor(self.sim)
        self.compute_observations()
        self.compute_reward()

    def _init_q1_object_surfaces(self):
        """Pre-load surface points + normals for all objects, allocate per-env buffers."""
        self._q1_env_obj_pts = torch.zeros(
            (self.num_envs, self._num_q1_obj_points, 3), device=self.device
        )
        self._q1_env_obj_norms = torch.zeros(
            (self.num_envs, self._num_q1_obj_points, 3), device=self.device
        )

        for i, fn in enumerate(self.object_fns):
            if fn not in self._q1_obj_surf_pts:
                mesh_path = self._q1_find_mesh_path(fn)
                if mesh_path is not None:
                    pts, nms = self._q1_load_mesh_surface(
                        mesh_path, num_points=self._num_q1_obj_points, device=self.device
                    )
                else:
                    pts = torch.randn(self._num_q1_obj_points, 3, device=self.device)
                    pts = pts / pts.norm(dim=-1, keepdim=True) * 0.05
                    nms = pts / pts.norm(dim=-1, keepdim=True)
                self._q1_obj_surf_pts[fn] = (pts, nms)

        for i in range(self.num_envs):
            fn = self.object_fns[i % len(self.object_fns)]
            pts, nms = self._q1_obj_surf_pts[fn]
            self._q1_env_obj_pts[i] = pts
            self._q1_env_obj_norms[i] = nms

        print(f"[Q1] Surface points loaded: {len(self._q1_obj_surf_pts)} objects, "
              f"env buf shape: {self._q1_env_obj_pts.shape}")

    def _q1_find_mesh_path(self, urdf_fn):
        base = os.path.splitext(os.path.basename(urdf_fn))[0]
        meshes_dir = os.path.join(
            self.asset_root, os.path.dirname(urdf_fn), '..', 'meshes'
        )
        for ext in ['.stl', '.obj', '.STL', '.OBJ']:
            path = os.path.join(meshes_dir, base + ext)
            if os.path.isfile(path):
                return path
        print(f"[Q1] WARNING: mesh not found for {urdf_fn}")
        return None

    @staticmethod
    def _q1_load_mesh_surface(mesh_path, num_points=256, device='cuda'):
        """Load mesh (OBJ/STL), area-weighted sample surface points + normals."""
        verts, faces = [], []
        ext = os.path.splitext(mesh_path)[1].lower()

        if ext == '.obj':
            try:
                with open(mesh_path, 'r') as f:
                    for line in f:
                        if line.startswith('v '):
                            parts = line.split()
                            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                        elif line.startswith('f '):
                            parts = line.split()
                            idxs = [int(p.split('/')[0]) - 1 for p in parts[1:]]
                            if len(idxs) >= 3:
                                faces.append(idxs[:3])
            except FileNotFoundError:
                pass
        elif ext == '.stl':
            try:
                if os.path.getsize(mesh_path) > 84:
                    with open(mesh_path, 'rb') as f:
                        f.read(80)
                        n_tri = int.from_bytes(f.read(4), 'little')
                        raw = np.frombuffer(f.read(), dtype=np.dtype([
                            ('normal', '<f4', 3),
                            ('v1', '<f4', 3), ('v2', '<f4', 3), ('v3', '<f4', 3),
                            ('attr', '<u2'),
                        ]))
                        for j, tri in enumerate(raw):
                            base = j * 3
                            verts.append(tri['v1'].tolist())
                            verts.append(tri['v2'].tolist())
                            verts.append(tri['v3'].tolist())
                            faces.append([base, base + 1, base + 2])
            except Exception as e:
                print(f"[Q1] STL read error: {e}")

        verts_np = np.array(verts, dtype=np.float32)
        faces_np = np.array(faces, dtype=np.int64)

        if len(faces_np) == 0 or len(verts_np) == 0:
            print(f"[Q1] WARNING: Empty mesh {mesh_path}, using fallback sphere")
            pts = torch.randn(num_points, 3, device=device)
            pts = pts / pts.norm(dim=-1, keepdim=True) * 0.05
            nms = pts / pts.norm(dim=-1, keepdim=True)
            return pts, nms

        v0, v1, v2 = verts_np[faces_np[:, 0]], verts_np[faces_np[:, 1]], verts_np[faces_np[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        face_areas = 0.5 * np.linalg.norm(cross, axis=1)
        face_normals = cross / (np.linalg.norm(cross, axis=1, keepdims=True) + 1e-8)

        area_cumsum = np.cumsum(face_areas) / face_areas.sum()
        rand_vals = np.random.rand(num_points)
        face_ids = np.searchsorted(area_cumsum, rand_vals) % len(faces_np)

        u, v = np.random.rand(num_points), np.random.rand(num_points)
        mask = u + v > 1
        u[mask], v[mask] = 1 - u[mask], 1 - v[mask]
        w = 1 - u - v

        f_idx = face_ids
        sampled_pts = (
            u[:, None] * verts_np[faces_np[f_idx, 0]] +
            v[:, None] * verts_np[faces_np[f_idx, 1]] +
            w[:, None] * verts_np[faces_np[f_idx, 2]]
        )
        sampled_norms = face_normals[f_idx]

        pts = torch.tensor(sampled_pts, dtype=torch.float32, device=device)
        nms = torch.tensor(sampled_norms, dtype=torch.float32, device=device)
        return pts, nms

    @staticmethod
    def _q1_quat_to_rot_matrix(quat_wxyz):
        qw, qx, qy, qz = quat_wxyz.unbind(-1)
        return torch.stack([
            torch.stack([1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qw*qz, 2*qx*qz + 2*qw*qy], dim=-1),
            torch.stack([2*qx*qy + 2*qw*qz, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qw*qx], dim=-1),
            torch.stack([2*qx*qz - 2*qw*qy, 2*qy*qz + 2*qw*qx, 1 - 2*qx**2 - 2*qy**2], dim=-1),
        ], dim=-2)

    def _compute_q1(self, env_ids=None):
        """Wrench-based Q1 force closure quality metric. If env_ids given, only compute for those envs."""
        if self._q1_env_obj_pts is None or self.q1_contact_body_indices is None:
            return torch.zeros(self.num_envs, device=self.device)

        dev = self.device
        full_result = torch.zeros(self.num_envs, device=dev)

        if env_ids is not None and len(env_ids) == 0:
            return full_result

        if env_ids is not None:
            ids = env_ids
            N = len(ids)
            body_pos = self.rigid_body_states[ids][:, self.q1_contact_body_indices, :3]
            obj_pos = self.object_pos[ids]
            obj_quat = self.object_rot[ids]
            env_pts = self._q1_env_obj_pts[ids]
            env_nms = self._q1_env_obj_norms[ids]
            cf = self.q1_cf_tensor[ids].to(dev)
        else:
            ids = None
            N = self.num_envs
            body_pos = self.rigid_body_states[:, self.q1_contact_body_indices, :3]
            obj_pos = self.object_pos
            obj_quat = self.object_rot
            env_pts = self._q1_env_obj_pts
            env_nms = self._q1_env_obj_norms
            cf = self.q1_cf_tensor.to(dev)

        rot_mat = self._q1_quat_to_rot_matrix(obj_quat)
        rotated_pts = torch.bmm(env_pts, rot_mat.transpose(1, 2))
        rotated_norms = torch.bmm(env_nms, rot_mat.transpose(1, 2))
        world_pts = obj_pos.unsqueeze(1) + rotated_pts
        world_norms = rotated_norms

        contact_forces = cf[:, self.q1_contact_body_indices, :]
        contact_force_mag = torch.norm(contact_forces, dim=2)
        contact_state = (contact_force_mag > 0.03).float()

        dist = torch.cdist(body_pos, world_pts)
        nearest_idx = dist.argmin(dim=-1)
        near_pts = world_pts.gather(1, nearest_idx.unsqueeze(-1).expand(-1, -1, 3))
        near_nms = world_norms.gather(1, nearest_idx.unsqueeze(-1).expand(-1, -1, 3))

        contact_w = contact_state
        surface_dir = near_pts - obj_pos.unsqueeze(1)
        surface_dir = surface_dir / surface_dir.norm(dim=-1, keepdim=True).clamp(1e-6)
        align = (surface_dir * near_nms).sum(dim=-1)
        contact_w *= (align > 0.2).float()

        forces = -near_nms / (near_nms.norm(dim=-1, keepdim=True) + 1e-8)
        forces *= contact_w.unsqueeze(-1)

        # If vertical-only mode, keep only z-component of forces
        if self.q1_vertical_only:
            forces = forces * torch.tensor([0, 0, 1], dtype=forces.dtype, device=dev)

        r_vec = near_pts - obj_pos.unsqueeze(1)
        torques = torch.cross(r_vec, forces, dim=-1)
        wrench = torch.cat([forces, torques], dim=-1)

        has_contact = contact_w.sum(dim=-1) > 0
        G = torch.bmm(wrench.transpose(1, 2), wrench)
        eigvals = torch.linalg.eigvalsh(G)
        eigvals = torch.clamp(eigvals, min=1e-6)
        isotropy = eigvals[:, 0] / eigvals[:, -1].clamp(min=1e-6)
        isotropy = isotropy * has_contact.float()

        contact_frac = (contact_w > 0.1).float().sum(dim=-1) / 22.0
        wrench_energy = wrench.norm(dim=-1).mean(dim=-1)

        f_norm = forces / (forces.norm(dim=-1, keepdim=True) + 1e-8)
        dot_matrix = torch.bmm(f_norm, f_norm.transpose(1, 2))
        upper_mask = torch.triu(torch.ones(22, 22, device=dev), diagonal=1).bool()
        opposing = (dot_matrix < -0.7) & upper_mask.unsqueeze(0).expand(N, -1, -1)
        antipodal = opposing.float().sum(dim=(1, 2)) / 22.0

        q1 = isotropy * 0.4 + contact_frac * 0.15 + wrench_energy * 0.1 + antipodal * 0.35

        if ids is not None:
            full_result[ids] = q1
            return full_result
        return q1

    # ======================== Collision Coverage ========================

    def _compute_collision_ratio(self):
        """Compute the fraction of hand rigid bodies in contact with the object.

        Returns a per-env raw ratio (0..1) without success gating.
        The caller multiplies by success in the reward formula.
        """
        cf = self.q1_cf_tensor[:, self.q1_contact_body_indices, :]
        contact_mag = torch.norm(cf, dim=-1)
        num_contact = (contact_mag > self.collision_force_threshold).float().sum(dim=-1)
        contact_ratio = num_contact / len(self.Q1_CONTACT_BODY_NAMES)
        return contact_ratio
