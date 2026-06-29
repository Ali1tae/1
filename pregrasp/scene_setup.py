"""
pregrasp/scene_setup.py

在 IsaacGym 中加载一个桌面和一个物体，让物体自然下落稳定后，
返回桌面信息以及以物体为中心的点云。
"""

import os
import sys
import argparse
import json
import yaml
import numpy as np

# 注意：isaacgym 必须在 torch 之前导入
from isaacgym import gymapi
from isaacgym import gymutil
import torch


# ---------------------------------------------------------------------------
# 从 tasks/utils.py 内联而来，避免导入 tasks/__init__.py 时触发 isaacgymenvs
# ---------------------------------------------------------------------------
def load_object_point_clouds(object_files, asset_root):
    """根据 URDF 路径加载预计算好的点云 .npy 文件。"""
    ret = []
    for fn in object_files:
        substrs = fn.split("/")
        assert len(substrs) == 3, f"Filename should be ObjDatasetName/urdf/xxx.urdf, got {fn}"
        pc_fn = os.path.join(substrs[0], "pointclouds", substrs[-1].replace(".urdf", ".npy"))
        print(f"物体文件: {fn} -> 点云文件: {pc_fn}")
        pc = np.load(os.path.join(asset_root, pc_fn))
        ret.append(pc)
    return ret


# transform_points 需要这些四元数工具；demo-grasp conda 环境中已包含 isaacgymenvs
from isaacgymenvs.utils.torch_jit_utils import quat_mul, quat_conjugate


@torch.jit.script
def transform_points(quat, pt_input):
    """用四元数旋转点，输入四元数格式为 [B,4]，顺序是 x,y,z,w。"""
    quat_con = quat_conjugate(quat)
    pt_new = quat_mul(quat_mul(quat, pt_input), quat_con)
    if len(pt_new.size()) == 3:
        return pt_new[:, :, :3]
    elif len(pt_new.size()) == 2:
        return pt_new[:, :3]


def farthest_point_sample(xyz, npoint, device, init=None):
    """
    输入：
        xyz: 点云数据，[B, N, 3]
        npoint: 需要采样的点数
    返回：
        centroids: 采样得到的点索引，[B, npoint]
    """
    B, N, C = xyz.size()
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    if init is not None:
        farthest = torch.tensor(init).long().reshape(B).to(device)
    else:
        farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, C)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def index_points(points, idx, device):
    """
    输入：
        points: 原始点数据，[B, N, C]
        idx: 采样索引，[B, S]
    返回：
        new_points: 按索引取出的点数据，[B, S, C]
    """
    B = points.size()[0]
    view_shape = list(idx.size())
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.size())
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="在 IsaacGym 中加载桌面和单个物体")
    parser.add_argument("--object_yaml", type=str,
                        default="union_ycb_unidex/union_ycb_debugset.yaml",
                        help="列出物体 URDF 的 YAML 文件路径，相对于 --asset_root")
    parser.add_argument("--object_index", type=int, default=0,
                        help="物体列表中的索引，默认 0")
    parser.add_argument("--table_height", type=float, default=0.018,
                        help="桌面表面高度，单位米，默认 0.018")
    parser.add_argument("--headless", action="store_true",
                        help="无窗口运行")
    parser.add_argument("--points", type=int, default=512,
                        help="物体点云下采样后的点数，默认 512")
    parser.add_argument("--asset_root", type=str, default="assets",
                        help="资产根目录，默认 assets")
    return parser.parse_args()


def make_sim_params():
    sim_params = gymapi.SimParams()
    sim_params.dt = 1.0 / 60.0
    sim_params.substeps = 2
    sim_params.up_axis = gymapi.UP_AXIS_Z
    sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)

    sim_params.physx.num_threads = 4
    sim_params.physx.solver_type = 1               # TGS 求解器
    sim_params.physx.num_position_iterations = 8
    sim_params.physx.num_velocity_iterations = 0
    sim_params.physx.contact_offset = 0.002
    sim_params.physx.rest_offset = 0.0
    sim_params.physx.bounce_threshold_velocity = 0.2
    sim_params.physx.max_depenetration_velocity = 1000.0
    sim_params.physx.default_buffer_size_multiplier = 5.0
    sim_params.physx.contact_collection = gymapi.ContactCollection.CC_NEVER

    sim_params.use_gpu_pipeline = True
    return sim_params


def create_table(gym, sim, table_height, asset_options):
    """创建一个盒子形状的桌面资产，并返回资产、初始位姿和桌面信息。"""
    table_thickness = 0.3
    table_dims = gymapi.Vec3(0.9, 0.8, table_thickness)

    table_asset = gym.create_box(sim, table_dims.x, table_dims.y, table_dims.z, asset_options)

    table_start_pose = gymapi.Transform()
    table_start_pose.p = gymapi.Vec3(0.51, -0.075,
                                     table_height - table_thickness / 2.0)

    table_info = {
        "position": (float(table_start_pose.p.x),
                     float(table_start_pose.p.y),
                     float(table_start_pose.p.z)),
        "dims": (table_dims.x, table_dims.y, table_thickness),
    }
    return table_asset, table_start_pose, table_info


def load_object_asset(gym, sim, asset_root, object_yaml_path, object_index):
    """从 YAML 列表中加载单个物体 URDF。"""
    with open(os.path.join(asset_root, object_yaml_path), "r") as f:
        object_fn_list = sorted(yaml.safe_load(f))

    if object_index >= len(object_fn_list):
        raise IndexError(f"object_index {object_index} >= list length {len(object_fn_list)}")

    object_asset_dir = object_yaml_path.split("/")[0] + "/urdf/"
    object_fn = os.path.join(object_asset_dir, object_fn_list[object_index])
    print(f"正在加载物体: {object_fn}")

    asset_options = gymapi.AssetOptions()
    asset_options.flip_visual_attachments = False
    asset_options.fix_base_link = False
    asset_options.disable_gravity = False
    asset_options.collapse_fixed_joints = True
    asset_options.thickness = 0.001
    asset_options.angular_damping = 0.01
    asset_options.vhacd_enabled = True
    asset_options.vhacd_params = gymapi.VhacdParams()
    asset_options.vhacd_params.resolution = 300000
    asset_options.use_physx_armature = True
    asset_options.default_dof_drive_mode = 0

    object_asset = gym.load_asset(sim, asset_root, object_fn, asset_options)
    return object_asset, object_fn


def load_object_pcl(asset_root, object_fn, num_points, device="cpu"):
    """加载单个物体的预计算点云，并按需要下采样。"""
    pcl_list = load_object_point_clouds([object_fn], asset_root)
    pcl = torch.from_numpy(pcl_list[0]).float().unsqueeze(0).to(device)  # [1, M, 3]

    # 如果原始点数超过目标点数，则使用 FPS 下采样。
    if pcl.shape[1] > num_points:
        idx = farthest_point_sample(pcl, num_points, device)
        pcl = index_points(pcl, idx, device)
    return pcl  # [1, N, 3]


def gymtorch_wrap(tensor):
    """将 IsaacGym tensor 转换为 PyTorch tensor。"""
    from isaacgym import gymtorch
    return gymtorch.wrap_tensor(tensor)


def to_jsonable(value):
    """递归转换返回结果，使 numpy 数组和标量可以写入 JSON。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def main():
    args = parse_args()

    # ---- 1. 获取 gym 接口并创建仿真 ----
    gym = gymapi.acquire_gym()
    sim_params = make_sim_params()
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
    if sim is None:
        raise RuntimeError("Failed to create IsaacGym simulation")

    # ---- 2. 加载资产。资产需要在创建 env 之前加载到 sim 中 ----
    # 这里不添加地面平面，让桌面本身接住物体。
    # 原项目默认也不依赖 z=0 的地面；如果添加地面，可能会和桌子产生重叠碰撞。

    # 桌面
    table_asset_opts = gymapi.AssetOptions()
    table_asset_opts.fix_base_link = True
    table_asset, table_start_pose, table_info = create_table(
        gym, sim, args.table_height, table_asset_opts
    )

    # 物体
    object_asset, object_fn = load_object_asset(
        gym, sim, args.asset_root, args.object_yaml, args.object_index
    )

    # ---- 3. 创建 viewer ----
    viewer = None
    if not args.headless:
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        if viewer is None:
            print("警告：无法创建 viewer 窗口")

    # ---- 4. 创建环境和 actor ----
    spacing = 1.2
    lower = gymapi.Vec3(-spacing, -spacing, 0.0)
    upper = gymapi.Vec3(spacing, spacing, spacing)
    env = gym.create_env(sim, lower, upper, 1)

    table_actor = gym.create_actor(env, table_asset, table_start_pose, "table", 0, -1, 0)
    table_idx = gym.get_actor_index(env, table_actor, gymapi.DOMAIN_SIM)

    # 将物体放在桌面中心上方，让它自然下落。
    # 高度留得稍大一些，便于确认物体已加载，并避免初始时嵌入桌面。
    object_start_pose = gymapi.Transform()
    cx = table_start_pose.p.x
    cy = table_start_pose.p.y
    object_start_z = args.table_height + 0.5
    object_start_pose.p = gymapi.Vec3(cx, cy, object_start_z)
    object_start_pose.r = gymapi.Quat(0, 0, 0, 1)

    object_actor = gym.create_actor(env, object_asset, object_start_pose, "object", 0, -1, 2)
    object_idx = gym.get_actor_index(env, object_actor, gymapi.DOMAIN_SIM)

    # ---- 5. 准备仿真，提交场景改动并分配 GPU buffer ----
    gym.prepare_sim(sim)

    # ---- 5b. 添加灯光，否则场景可能非常暗 ----
    l0 = gymapi.Vec3(0.6, 0.6, 0.6)
    a0 = gymapi.Vec3(0.3, 0.3, 0.3)
    gym.set_light_parameters(sim, 0, l0, a0, gymapi.Vec3(1, 1, 1))
    l1 = gymapi.Vec3(0.6, 0.6, 0.6)
    a1 = gymapi.Vec3(0.3, 0.3, 0.3)
    gym.set_light_parameters(sim, 1, l1, a1, gymapi.Vec3(-1, -1, 1))
    l2 = gymapi.Vec3(0.6, 0.6, 0.6)
    a2 = gymapi.Vec3(0.3, 0.3, 0.3)
    gym.set_light_parameters(sim, 2, l2, a2, gymapi.Vec3(0, 1, 1))

    # 获取 root-state tensor，用于在下落过程中跟踪物体位置。
    _root_state_tensor = gym.acquire_actor_root_state_tensor(sim)
    _root_state_buf = gymtorch_wrap(_root_state_tensor)  # [num_actors, 13]

    # ---- 6. 设置 viewer 相机，使其看向桌面上的物体 ----
    if viewer is not None:
        cam_pos = gymapi.Vec3(cx + 1.0, cy - 1.0, args.table_height + 0.8)
        cam_target = gymapi.Vec3(cx, cy, args.table_height + 0.15)
        gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)

    # ---- 7. 运行物理仿真，让物体下落并稳定 ----
    print("开始仿真 2 秒，让物体自然下落并稳定 ...")
    print(f"桌面中心（z_surface={args.table_height:.3f}），物体初始 z={object_start_z:.3f}")
    settle_time = 2.0
    settle_steps = int(settle_time / sim_params.dt)
    for step in range(settle_steps):
        gym.simulate(sim)
        gym.fetch_results(sim, True)

        # 每 20 步打印一次物体高度，用于确认物体是否在正常下落。
        if step % 20 == 0:
            gym.refresh_actor_root_state_tensor(sim)
            z_obj = _root_state_buf[object_idx, 2].item()
            print(f"  step {step:3d}: 物体 z = {z_obj:.4f}")
        if viewer is not None:
            gym.step_graphics(sim)
            gym.draw_viewer(viewer, sim, False)
            gym.sync_frame_time(sim)

    # ---- 8. 读取物体最终 root state，也就是世界坐标系下的位姿 ----
    gym.refresh_actor_root_state_tensor(sim)
    root_state_tensor = gym.acquire_actor_root_state_tensor(sim)
    root_state = gymtorch_wrap(root_state_tensor)  # 形状为 [num_actors, 13]
    object_state = root_state[object_idx].cpu().numpy()  # [x,y,z, qx,qy,qz,qw, vx,vy,vz, wx,wy,wz]
    object_pos = object_state[0:3]
    object_quat = object_state[3:7]

    print(f"\n物体最终位姿:")
    print(f"  位置 (xyz):      [{object_pos[0]:.4f}, {object_pos[1]:.4f}, {object_pos[2]:.4f}]")
    print(f"  四元数 (wxyz):   [{object_quat[3]:.4f}, {object_quat[0]:.4f}, {object_quat[1]:.4f}, {object_quat[2]:.4f}]")

    # ---- 9. 将预计算的物体点云转换到掉落后的位姿，并构造以物体为中心的点云 ----
    print(f"\n桌面信息:")
    print(f"  中心 (xyz):      [{table_info['position'][0]:.3f}, {table_info['position'][1]:.3f}, {table_info['position'][2]:.3f}]")
    print(f"  尺寸 (长×宽×厚): {table_info['dims']}")

    object_pcl_obj_frame = load_object_pcl(args.asset_root, object_fn, args.points)
    # object_pcl_obj_frame: CPU 上的 [1, N, 3]

    # 先转换到世界坐标系：p_world = quat_rotate(q_ow, p_obj) + pos_ow
    quat_t = torch.tensor(object_quat, dtype=torch.float32).unsqueeze(0)         # [1, 4]  qx,qy,qz,qw
    pos_t = torch.tensor(object_pos, dtype=torch.float32).unsqueeze(0)           # [1, 3]
    N = object_pcl_obj_frame.shape[1]

    # 构造 w=0 的齐次点云 [1,N,4]，并将四元数扩展到同样的形状。
    append_w = torch.zeros(1, N, 1)
    pcl_homo = torch.cat([object_pcl_obj_frame, append_w], dim=2)               # [1,N,4]
    quat_expanded = quat_t.unsqueeze(1).expand(-1, N, -1)                        # [1,N,4]
    pcl_world = transform_points(quat_expanded, pcl_homo)                        # [1,N,3]
    pcl_world = pcl_world + pos_t.unsqueeze(1)                                   # [1,N,3]

    # 以“掉落后的物体点云几何中心”为中心，避免受 URDF/root 原点偏移影响。
    object_cloud_center = pcl_world.mean(dim=1)                                  # [1,3]
    pcl_centered = pcl_world - object_cloud_center.unsqueeze(1)                  # [1,N,3]

    # 同时保留一个以 IsaacGym root 原点为中心的版本，便于调试模型原点偏移。
    pcl_root_centered = pcl_world - pos_t.unsqueeze(1)                           # [1,N,3]

    pcl_np = pcl_centered.squeeze(0).numpy()  # [N, 3]
    pcl_world_np = pcl_world.squeeze(0).numpy()
    pcl_root_centered_np = pcl_root_centered.squeeze(0).numpy()
    object_cloud_center_np = object_cloud_center.squeeze(0).numpy()

    # 桌面信息也转换到同一个物体中心坐标系。
    table_center_world = np.array(table_info["position"], dtype=np.float32)
    table_center_centered = table_center_world - object_cloud_center_np
    table_surface_height_centered = float(args.table_height - object_cloud_center_np[2])
    table_info_centered = {
        "position": (float(table_center_centered[0]),
                     float(table_center_centered[1]),
                     float(table_center_centered[2])),
        "surface_height": table_surface_height_centered,
        "dims": table_info["dims"],
    }

    print(f"\n物体点云:")
    print(f"  形状:            {pcl_np.shape}")
    print(f"  点云中心(世界系): [{object_cloud_center_np[0]:.4f}, {object_cloud_center_np[1]:.4f}, {object_cloud_center_np[2]:.4f}]")
    print(f"  x 范围:          [{pcl_np[:,0].min():.4f}, {pcl_np[:,0].max():.4f}]")
    print(f"  y 范围:          [{pcl_np[:,1].min():.4f}, {pcl_np[:,1].max():.4f}]")
    print(f"  z 范围:          [{pcl_np[:,2].min():.4f}, {pcl_np[:,2].max():.4f}]")

    print(f"\n以物体为中心的桌面信息:")
    print(f"  桌面中心 (xyz):  [{table_info_centered['position'][0]:.4f}, {table_info_centered['position'][1]:.4f}, {table_info_centered['position'][2]:.4f}]")
    print(f"  桌面表面 z:      {table_info_centered['surface_height']:.4f}")
    print(f"  尺寸 (长×宽×厚): {table_info_centered['dims']}")

    # ---- 10. 如果是交互模式，则保持 viewer 窗口打开 ----
    if viewer is not None:
        print("\nViewer 正在运行。关闭窗口或按 Ctrl+C 退出。")
        try:
            while not gym.query_viewer_has_closed(viewer):
                gym.simulate(sim)
                gym.fetch_results(sim, True)
                gym.step_graphics(sim)
                gym.draw_viewer(viewer, sim, False)
                gym.sync_frame_time(sim)
        except KeyboardInterrupt:
            pass

    # ---- 11. 清理资源 ----
    if viewer is not None:
        gym.destroy_viewer(viewer)
    gym.destroy_sim(sim)

    return {
        # table: 以物体点云几何中心为原点的桌面信息；position 是桌面盒子中心，surface_height 是桌面表面 z。
        "table": table_info_centered,
        # table_centered: table 的同义字段，便于调用方明确这是物体中心坐标系下的信息。
        "table_centered": table_info_centered,
        # table_world: 世界坐标系下的原始桌面信息；position 是桌面盒子中心，dims 是长、宽、厚。
        "table_world": table_info,
        # object_point_cloud: 主输出点云，已以掉落后的物体点云几何中心为原点。
        "object_point_cloud": pcl_np,
        # object_point_cloud_centered: object_point_cloud 的同义字段。
        "object_point_cloud_centered": pcl_np,
        # object_point_cloud_world: 掉落后物体点云在世界坐标系下的位置。
        "object_point_cloud_world": pcl_world_np,
        # object_point_cloud_root_centered: 以 IsaacGym root 原点为中心的点云，用于排查模型原点偏移。
        "object_point_cloud_root_centered": pcl_root_centered_np,
        # object_point_cloud_center_world: 物体点云几何中心在世界坐标系下的位置。
        "object_point_cloud_center_world": object_cloud_center_np,
        # object_pose: 掉落后 IsaacGym root pose；position 是 root 世界坐标，quat_xyzw 是四元数。
        "object_pose": {"position": object_pos, "quat_xyzw": object_quat},
    }


if __name__ == "__main__":
    result = main()

    # ===== 测试保存块：不需要保存 JSON 时，将下面这个开关改成 False 即可。=====
    SAVE_TEST_JSON = True
    TEST_JSON_PATH = os.path.join(os.path.dirname(__file__), "scene_setup_result.json")
    if SAVE_TEST_JSON:
        with open(TEST_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(to_jsonable(result), f, ensure_ascii=False, indent=2)
        print(f"\n已保存返回结果 JSON: {TEST_JSON_PATH}")
    # ===== 测试保存块结束 =====
