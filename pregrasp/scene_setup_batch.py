"""
pregrasp/scene_setup_batch.py

批量读取指定文件夹下的 .obj 文件，在仿真中落到桌面上稳定后，
输出每个物体的桌面信息与世界坐标系下的点云，分别保存为 JSON 文件。

工作流程：
  OBJ → trimesh.sample_surface（物体坐标系点云）
  OBJ → 临时 URDF → IsaacGym load_asset（VHACD 凸分解）→ 多 env 并行沉降
  获取世界位姿 → 刚体变换点云 → FPS 降采样 → JSON


# 无头模式批量处理
python pregrasp/scene_setup_batch.py \
    --obj_folder /path/to/your/obj/files \
    --output_folder ./pregrasp_output \
    --headless

# 带窗口查看
python pregrasp/scene_setup_batch.py \
    --obj_folder /mnt/data01/data_zzl/dexGrasp/Realdex/meshdata \
    --output_folder /mnt/data01/data_zzl/dexGrasp/Realdex/pointcloud_with_table
"""

import os
import sys
import argparse
import json
import tempfile
import glob
import numpy as np

# 注意：isaacgym 必须在 torch 之前导入
from isaacgym import gymapi
import torch
import trimesh

# transform_points 需要的四元数工具
from isaacgymenvs.utils.torch_jit_utils import quat_mul, quat_conjugate


# ---------------------------------------------------------------------------
# 从 tasks/utils.py 内联的工具函数
# ---------------------------------------------------------------------------
@torch.jit.script
def transform_points(quat, pt_input):
    quat_con = quat_conjugate(quat)
    pt_new = quat_mul(quat_mul(quat, pt_input), quat_con)
    if len(pt_new.size()) == 3:
        return pt_new[:, :, :3]
    elif len(pt_new.size()) == 2:
        return pt_new[:, :3]


def farthest_point_sample(xyz, npoint, device, init=None):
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
    B = points.size()[0]
    view_shape = list(idx.size())
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.size())
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def gymtorch_wrap(tensor):
    from isaacgym import gymtorch
    return gymtorch.wrap_tensor(tensor)
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="批量处理 .obj 物体文件")
    parser.add_argument("--obj_folder", type=str, required=True,
                        help="包含 .obj 文件的文件夹路径")
    parser.add_argument("--output_folder", type=str, default="./pregrasp_output",
                        help="JSON 输出目录，默认 ./pregrasp_output")
    parser.add_argument("--table_height", type=float, default=0.018,
                        help="桌面表面高度，单位米，默认 0.018")
    parser.add_argument("--headless", action="store_true",
                        help="无窗口运行")
    parser.add_argument("--points", type=int, default=512,
                        help="点云 FPS 降采样后的点数，默认 512")
    parser.add_argument("--surface_samples", type=int, default=8192,
                        help="从 OBJ 网格表面采样的初始点数，默认 8192")
    parser.add_argument("--drop_clearance", type=float, default=0.25,
                        help="物体最低点相对桌面表面的初始悬空高度，单位米，默认 0.25")
    return parser.parse_args()


def make_sim_params():
    sim_params = gymapi.SimParams()
    sim_params.dt = 1.0 / 60.0
    sim_params.substeps = 2
    sim_params.up_axis = gymapi.UP_AXIS_Z
    sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
    sim_params.physx.num_threads = 4
    sim_params.physx.solver_type = 1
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


def generate_temp_urdf(obj_path):
    """为一个 .obj 网格生成最小化 URDF 字符串。
    visual 和 collision 使用同一个网格，collision 由 VHACD 自动凸分解。
    """
    abs_path = os.path.abspath(obj_path)
    obj_name = os.path.splitext(os.path.basename(obj_path))[0]

    return f"""<?xml version="1.0" encoding="utf-8"?>
<robot name="{obj_name}">
  <link name="{obj_name}_link">
    <inertial>
      <mass value="0.1"/>
      <inertia ixx="0.001" ixy="0.0" ixz="0.0" iyy="0.001" iyz="0.0" izz="0.001"/>
      <origin xyz="0 0 0" rpy="0 0 0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{abs_path}" scale="1.0 1.0 1.0"/>
      </geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{abs_path}" scale="1.0 1.0 1.0"/>
      </geometry>
    </collision>
  </link>
</robot>"""


def load_obj_asset(gym, sim, urdf_string, obj_name):
    """将 URDF 字符串写入临时文件并加载为 IsaacGym 资产，返回 (asset, tmp_dir)。"""
    tmp_dir = tempfile.mkdtemp(prefix="pregrasp_")
    urdf_path = os.path.join(tmp_dir, f"{obj_name}.urdf")
    with open(urdf_path, "w") as f:
        f.write(urdf_string)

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

    # load_asset 的第二个参数必须是 URDF 所在目录，第三个参数才是 URDF 文件名。
    # 这里 URDF 是脚本临时生成的，所以 asset_root 使用 tmp_dir。
    asset = gym.load_asset(sim, tmp_dir, os.path.basename(urdf_path), asset_options)
    return asset, tmp_dir


def sample_obj_surface(obj_path, num_samples):
    """从 OBJ 网格表面均匀采样点，返回 [num_samples, 3] float32 数组（物体坐标系）。"""
    mesh = load_obj_mesh(obj_path)
    pts, _ = trimesh.sample.sample_surface(mesh, num_samples)
    return pts.astype(np.float32)


def load_obj_mesh(obj_path):
    """加载 OBJ，并在包含多个 geometry 时合并为单个 Trimesh。"""
    mesh = trimesh.load(obj_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geoms = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"{obj_path} 中未找到网格")
        mesh = trimesh.util.concatenate(geoms)
    return mesh


def mesh_info(obj_path):
    """获取 OBJ 本地坐标系下的包围盒信息，用于设置初始高度和调试尺度/原点。"""
    mesh = load_obj_mesh(obj_path)
    bounds = mesh.bounds.astype(np.float32)
    extents = mesh.extents.astype(np.float32)
    centroid = mesh.bounding_box.centroid.astype(np.float32)
    return {
        "bounds_min": bounds[0],
        "bounds_max": bounds[1],
        "extents": extents,
        "centroid": centroid,
    }


def flatten_for_json(arr):
    """递归转换 numpy / torch → Python 原生类型，使其可 JSON 序列化。"""
    if isinstance(arr, np.ndarray):
        return arr.tolist()
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().tolist()
    if isinstance(arr, (np.floating, np.integer)):
        return arr.item()
    if isinstance(arr, dict):
        return {k: flatten_for_json(v) for k, v in arr.items()}
    if isinstance(arr, (list, tuple)):
        return [flatten_for_json(v) for v in arr]
    return arr


def create_table(gym, sim, table_height, asset_options):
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


def main():
    args = parse_args()

    # ---- 1. 扫描 OBJ 文件 ----
    obj_paths = sorted(glob.glob(os.path.join(args.obj_folder, "*.obj")))
    if not obj_paths:
        print(f"[错误] 在 {args.obj_folder} 下未找到任何 .obj 文件")
        sys.exit(1)

    MAX_PER_BATCH = 256
    if len(obj_paths) > MAX_PER_BATCH:
        print(f"[注意] 物体数量 ({len(obj_paths)}) 超过单批上限 ({MAX_PER_BATCH})，仅处理前 {MAX_PER_BATCH} 个")
        obj_paths = obj_paths[:MAX_PER_BATCH]

    num_objects = len(obj_paths)
    print(f"找到 {num_objects} 个 .obj 文件")

    os.makedirs(args.output_folder, exist_ok=True)

    # ---- 2. 预采样 OBJ 表面点云（物体坐标系）----
    print("预采样 OBJ 表面点云 ...")
    obj_pcls_local = []
    obj_names = []
    obj_mesh_infos = []
    for i, p in enumerate(obj_paths):
        name = os.path.splitext(os.path.basename(p))[0]
        obj_names.append(name)
        obj_pcls_local.append(sample_obj_surface(p, args.surface_samples))
        info = mesh_info(p)
        obj_mesh_infos.append(info)
        print(f"  [{i+1:3d}/{num_objects}] {name}  ({obj_pcls_local[-1].shape[0]} 个表面点)  "
              f"尺寸={info['extents'].tolist()}  中心={info['centroid'].tolist()}")

    # ---- 3. 初始化 IsaacGym ----
    gym = gymapi.acquire_gym()
    sim_params = make_sim_params()
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
    if sim is None:
        raise RuntimeError("无法创建 IsaacGym 仿真")

    viewer = None
    if not args.headless:
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        if viewer is None:
            print("警告: 无法创建 viewer")

    # ---- 4. 加载资产 ----
    table_asset_opts = gymapi.AssetOptions()
    table_asset_opts.fix_base_link = True
    table_asset, table_start_pose, table_info = create_table(
        gym, sim, args.table_height, table_asset_opts
    )

    object_assets = []
    tmp_dirs = []
    for i, p in enumerate(obj_paths):
        urdf_str = generate_temp_urdf(p)
        asset, tmp_dir = load_obj_asset(gym, sim, urdf_str, obj_names[i])
        object_assets.append(asset)
        tmp_dirs.append(tmp_dir)

    # ---- 5. 创建环境 ----
    num_per_row = int(np.ceil(np.sqrt(num_objects)))
    spacing = 1.2
    lower = gymapi.Vec3(-spacing, -spacing, 0.0)
    upper = gymapi.Vec3(spacing, spacing, spacing)

    object_indices = []
    table_indices = []
    cx = table_start_pose.p.x
    cy = table_start_pose.p.y

    for i in range(num_objects):
        env = gym.create_env(sim, lower, upper, num_per_row)
        table_actor = gym.create_actor(env, table_asset, table_start_pose, "table", i, -1, 0)
        table_indices.append(gym.get_actor_index(env, table_actor, gymapi.DOMAIN_SIM))

        obj_start = gymapi.Transform()
        # OBJ 是动态构建 URDF 后直接加载的，root 原点不一定在几何中心。
        # 用本地包围盒最低点计算 root_z，确保物体本体初始时位于桌面上方。
        local_min_z = float(obj_mesh_infos[i]["bounds_min"][2])
        root_z = args.table_height + args.drop_clearance - local_min_z
        obj_start.p = gymapi.Vec3(cx, cy, root_z)
        obj_start.r = gymapi.Quat(0, 0, 0, 1)
        obj_actor = gym.create_actor(env, object_assets[i], obj_start,
                                     f"obj_{i}", i, -1, 2)
        object_indices.append(gym.get_actor_index(env, obj_actor, gymapi.DOMAIN_SIM))
        print(f"  初始放置 {obj_names[i]}: root_z={root_z:.4f}, local_min_z={local_min_z:.4f}")

    # ---- 6. 准备仿真 ----
    gym.prepare_sim(sim)

    for idx, (li, ai, di) in enumerate([
        (gymapi.Vec3(0.6, 0.6, 0.6), gymapi.Vec3(0.3, 0.3, 0.3), gymapi.Vec3(1, 1, 1)),
        (gymapi.Vec3(0.6, 0.6, 0.6), gymapi.Vec3(0.3, 0.3, 0.3), gymapi.Vec3(-1, -1, 1)),
        (gymapi.Vec3(0.6, 0.6, 0.6), gymapi.Vec3(0.3, 0.3, 0.3), gymapi.Vec3(0, 1, 1)),
    ]):
        gym.set_light_parameters(sim, idx, li, ai, di)

    root_state_tensor = gym.acquire_actor_root_state_tensor(sim)
    root_state_buf = gymtorch_wrap(root_state_tensor)
    gym.refresh_actor_root_state_tensor(sim)

    if viewer is not None and object_indices:
        first_obj = root_state_buf[object_indices[0]]
        cam_target = gymapi.Vec3(float(first_obj[0]), float(first_obj[1]), float(args.table_height + 0.1))
        cam_pos = gymapi.Vec3(float(first_obj[0] + 0.8),
                              float(first_obj[1] - 0.8),
                              float(args.table_height + 0.7))
        gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)

    # ---- 7. 物理沉降 ----
    print(f"\n仿真沉降 {num_objects} 个物体 ...")
    settle_time = 2.0
    settle_steps = int(settle_time / sim_params.dt)
    for step in range(settle_steps):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        if step % 30 == 0:
            gym.refresh_actor_root_state_tensor(sim)
            z_min = min(root_state_buf[object_indices[i], 2].item() for i in range(num_objects))
            z_max = max(root_state_buf[object_indices[i], 2].item() for i in range(num_objects))
            print(f"  步 {step:3d}: z 范围 [{z_min:.4f}, {z_max:.4f}]")
        if viewer is not None:
            gym.step_graphics(sim)
            gym.draw_viewer(viewer, sim, True)
            gym.sync_frame_time(sim)

    gym.refresh_actor_root_state_tensor(sim)

    # ---- 8. 提取结果并保存 JSON（与 scene_setup.py 输出结构一致）----
    print(f"\n保存结果到 {args.output_folder} ...")
    for i in range(num_objects):
        name = obj_names[i]
        state = root_state_buf[object_indices[i]].cpu().numpy()
        obj_pos = state[0:3]
        obj_quat = state[3:7]  # qx,qy,qz,qw

        # 物体坐标系点云 → 世界坐标系
        pcl_local = torch.from_numpy(obj_pcls_local[i]).float().unsqueeze(0)
        quat_t = torch.tensor(obj_quat, dtype=torch.float32).unsqueeze(0)
        pos_t = torch.tensor(obj_pos, dtype=torch.float32).unsqueeze(0)
        N = pcl_local.shape[1]

        pcl_homo = torch.cat([pcl_local, torch.zeros(1, N, 1)], dim=2)
        quat_expanded = quat_t.unsqueeze(1).expand(-1, N, -1)
        pcl_world = transform_points(quat_expanded, pcl_homo) + pos_t.unsqueeze(1)

        # FPS 降采样
        if pcl_world.shape[1] > args.points:
            idx = farthest_point_sample(pcl_world, args.points, device="cpu")
            pcl_world = index_points(pcl_world, idx, device="cpu")

        # 以物体点云几何中心为原点，避免 URDF/root 原点偏移的影响
        object_cloud_center = pcl_world.mean(dim=1)                                  # [1, 3]
        pcl_centered = pcl_world - object_cloud_center.unsqueeze(1)                 # [1, N, 3]
        pcl_root_centered = pcl_world - pos_t.unsqueeze(1)                          # [1, N, 3]

        pcl_np = pcl_centered.squeeze(0).numpy()                                    # [N, 3]
        pcl_world_np = pcl_world.squeeze(0).numpy()
        pcl_root_centered_np = pcl_root_centered.squeeze(0).numpy()
        object_cloud_center_np = object_cloud_center.squeeze(0).numpy()

        # 桌面信息也转换到物体点云几何中心坐标系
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

        result = {
            # 物体为中心坐标系下的桌面信息
            "table": table_info_centered,
            "table_centered": table_info_centered,
            # 世界坐标系下的桌面信息
            "table_world": table_info,
            # 主输出点云：以掉落后物体点云几何中心为原点
            "object_point_cloud": pcl_np,
            "object_point_cloud_centered": pcl_np,
            # 世界坐标系下的点云
            "object_point_cloud_world": pcl_world_np,
            # 以 IsaacGym root 原点为中心的点云（用于调试模型原点偏移）
            "object_point_cloud_root_centered": pcl_root_centered_np,
            # 物体点云几何中心在世界坐标系下的位置
            "object_point_cloud_center_world": object_cloud_center_np,
            # IsaacGym root 世界位姿
            "object_pose": {"position": obj_pos, "quat_xyzw": obj_quat},
            # 额外元信息
            "obj_file": os.path.abspath(obj_paths[i]),
            "obj_name": name,
            "obj_mesh_centroid": obj_mesh_infos[i]["centroid"],
            "obj_mesh_bounds_min": obj_mesh_infos[i]["bounds_min"],
            "obj_mesh_bounds_max": obj_mesh_infos[i]["bounds_max"],
            "obj_mesh_extents": obj_mesh_infos[i]["extents"],
        }

        out_path = os.path.join(args.output_folder, f"{name}.json")
        with open(out_path, "w") as f:
            json.dump(flatten_for_json(result), f, indent=2)
        print(f"  [{i+1:3d}/{num_objects}] {name}.json  "
              f"pose=({obj_pos[0]:.3f},{obj_pos[1]:.3f},{obj_pos[2]:.3f})  "
              f"cloud_center_z={object_cloud_center_np[2]:.4f}")

    # ---- 9. 交互查看 ----
    if viewer is not None:
        print("\nViewer 运行中，关闭窗口或 Ctrl+C 退出。")
        try:
            while not gym.query_viewer_has_closed(viewer):
                gym.simulate(sim)
                gym.fetch_results(sim, True)
                gym.step_graphics(sim)
                gym.draw_viewer(viewer, sim, True)
                gym.sync_frame_time(sim)
        except KeyboardInterrupt:
            pass

    # ---- 10. 清理 ----
    if viewer is not None:
        gym.destroy_viewer(viewer)
    gym.destroy_sim(sim)

    for d in tmp_dirs:
        try:
            for fn in os.listdir(d):
                os.remove(os.path.join(d, fn))
            os.rmdir(d)
        except OSError:
            pass

    print("完成。")


if __name__ == "__main__":
    main()
