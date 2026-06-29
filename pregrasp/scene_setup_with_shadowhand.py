"""
pregrasp/scene_setup_with_shadowhand.py

加载已保存的桌面/物体场景，并按照推理结果中的第一条 qpos33
在 IsaacGym 中添加一个指定位置和手势的 ShadowHand。
"""

import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import yaml

# 注意：isaacgym 必须在 torch 之前导入。本脚本不直接使用 torch。
from isaacgym import gymapi


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

# HandModel 加载 ShadowHand mesh 后会做这个坐标转换：
# vertices[:, [0, 2, 1]] 且新的 y 取负，即 [x, y, z] -> [x, -z, y]。
# 如果 Gym 直接加载原始 OBJ，外观会和 HandModel/推理可视化相差约 90 度。
SHADOWHAND_MESH_TO_HANDMODEL_ROTATION = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)


def parse_args():
    parser = argparse.ArgumentParser(description="加载桌面、物体，并添加推理结果中的 ShadowHand")
    parser.add_argument("--scene_json", type=str,
                        default=os.path.join(SCRIPT_DIR, "scene_setup_result.json"),
                        help="scene_setup.py 保存的场景 JSON，包含物体中心和桌面信息")
    parser.add_argument("--prediction_json", type=str,
                        default=os.path.join(SCRIPT_DIR, "pred_qpos33_scene_setup.json"),
                        help="预抓取推理输出 JSON")
    parser.add_argument("--sample_index", type=int, default=0,
                        help="使用第几个推理候选，默认 0，即第一条")
    parser.add_argument("--asset_root", type=str, default=os.path.join(REPO_ROOT, "assets"),
                        help="资产根目录")
    parser.add_argument("--object_yaml", type=str,
                        default="union_ycb_unidex/union_ycb_debugset.yaml",
                        help="列出物体 URDF 的 YAML 文件路径，相对于 --asset_root")
    parser.add_argument("--object_index", type=int, default=0,
                        help="物体列表索引，需要和生成 scene_json 时一致")
    parser.add_argument("--shadowhand_source_urdf", type=str,
                        default="urdf/sr_grasp_description/urdf/shadowhand.urdf",
                        help="原始 ShadowHand URDF，相对于 --asset_root")
    parser.add_argument("--shadowhand_movable_urdf", type=str,
                        default="urdf/sr_grasp_description/urdf/pregrasp_movable_shadowhand.urdf",
                        help="Gym 模式自动生成并加载的带 6 自由度根节点 URDF，相对于 --asset_root")
    parser.add_argument("--shadowhand_parts_dir", type=str,
                        default=os.path.join(SCRIPT_DIR, "shadowhand_parts"),
                        help="脚本生成的单零件可视化 URDF 目录")
    parser.add_argument("--hand_mode", choices=["gym", "visual"], default="gym",
                        help="gym: 按说明转换成 30 维 DOF；visual: 纯几何零件可视化")
    parser.add_argument("--mesh_frame_correction", choices=["handmodel", "none", "handmodel_inverse"],
                        default="handmodel",
                        help="ShadowHand mesh 坐标修正；默认 handmodel，使 Gym 外观对齐 HandModel")
    parser.add_argument("--hand_scale", type=float, default=1.0,
                        help="纯几何可视化整体缩放，默认 1.0；若需完全复现 HandModel 默认输出可尝试 2.0")
    parser.add_argument("--headless", action="store_true",
                        help="无窗口运行")
    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_mesh_frame_correction(name):
    """返回 ShadowHand mesh 从原始 OBJ 坐标到目标显示坐标的修正矩阵。"""
    if name == "none":
        return np.eye(3, dtype=np.float64)
    if name == "handmodel":
        return SHADOWHAND_MESH_TO_HANDMODEL_ROTATION
    if name == "handmodel_inverse":
        return SHADOWHAND_MESH_TO_HANDMODEL_ROTATION.T
    raise ValueError(f"未知 mesh_frame_correction: {name}")


def apply_mesh_frame_correction_to_urdf_body(body, correction):
    """
    修改 URDF body 中所有 mesh visual 的 origin rpy。
    只改 visual，不改 link/joint，因此不会改变各零件 FK 位置。
    """
    if np.allclose(correction, np.eye(3)):
        return body

    wrapper = ET.fromstring(f"<robot>{body}</robot>")
    for link in wrapper.findall("link"):
        for visual in link.findall("visual"):
            geometry = visual.find("geometry")
            if geometry is None or geometry.find("mesh") is None:
                continue

            origin = visual.find("origin")
            if origin is None:
                origin = ET.SubElement(visual, "origin")
            origin_xyz = origin.attrib.get("xyz", "0 0 0")
            origin_rpy = parse_xyz(origin.attrib.get("rpy"))
            corrected_rpy = matrix_to_rpy(rpy_to_matrix(origin_rpy) @ correction)
            origin.set("xyz", origin_xyz)
            origin.set("rpy", f"{corrected_rpy[0]} {corrected_rpy[1]} {corrected_rpy[2]}")

    return "\n".join(ET.tostring(child, encoding="unicode") for child in wrapper)


def ensure_movable_shadowhand_urdf(asset_root, source_urdf, output_urdf, mesh_frame_correction):
    """
    原始 shadowhand.urdf 只有 24 个手部关节。
    Gym 模式需要 [translation3, rpy3, joints24]，因此生成一个带 6 个根 DOF 的派生 URDF。
    """
    source_path = os.path.join(asset_root, source_urdf)
    output_path = os.path.join(asset_root, output_urdf)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(source_path, "r", encoding="utf-8") as f:
        src = f.read()

    robot_start = src.find("<robot")
    robot_open_end = src.find(">", robot_start)
    robot_close = src.rfind("</robot>")
    if robot_start < 0 or robot_open_end < 0 or robot_close < 0:
        raise ValueError(f"无法解析 ShadowHand URDF: {source_path}")

    body = src[robot_open_end + 1:robot_close].strip()
    body = apply_mesh_frame_correction_to_urdf_body(
        body, get_mesh_frame_correction(mesh_frame_correction)
    )
    movable_prefix = """
  <link name="base"/>
  <link name="baseX"/>
  <link name="baseY"/>
  <link name="baseZ"/>
  <link name="baseROLL"/>
  <link name="basePITCH"/>
  <link name="baseYAW"/>

  <joint name="baseJX" type="prismatic">
    <parent link="base"/>
    <child link="baseX"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-2.0" upper="2.0" effort="1000" velocity="10"/>
  </joint>
  <joint name="baseJY" type="prismatic">
    <parent link="baseX"/>
    <child link="baseY"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="1000" velocity="10"/>
  </joint>
  <joint name="baseJZ" type="prismatic">
    <parent link="baseY"/>
    <child link="baseZ"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" effort="1000" velocity="10"/>
  </joint>
  <joint name="baseJROLL" type="revolute">
    <parent link="baseZ"/>
    <child link="baseROLL"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="1000" velocity="10"/>
  </joint>
  <joint name="baseJPITCH" type="revolute">
    <parent link="baseROLL"/>
    <child link="basePITCH"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="1000" velocity="10"/>
  </joint>
  <joint name="baseJYAW" type="revolute">
    <parent link="basePITCH"/>
    <child link="baseYAW"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.1415927" upper="3.1415927" effort="1000" velocity="10"/>
  </joint>
  <joint name="base_to_forearm" type="fixed">
    <parent link="baseYAW"/>
    <child link="forearm"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
""".strip()

    generated = "<?xml version=\"1.0\"?>\n<robot name=\"pregrasp_movable_shadowhand\">\n"
    generated += movable_prefix + "\n\n" + body + "\n</robot>\n"

    should_write = True
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            should_write = f.read() != generated
    if should_write:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(generated)
        print(f"已生成 Gym movable ShadowHand URDF: {output_path}")

    return output_urdf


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

    # 本脚本只做单场景摆放和查看，不需要 GPU tensor pipeline。
    sim_params.use_gpu_pipeline = False
    return sim_params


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


def robust_rotation_6d_to_matrix(rot6d):
    """
    按 pregrasp/shadowhand/rot6d.py 中 robust_compute_rotation_matrix_from_ortho6d
    的逻辑，将 6D rotation 转成 3x3 旋转矩阵。
    """
    x_raw = np.asarray(rot6d[:3], dtype=np.float64)
    y_raw = np.asarray(rot6d[3:6], dtype=np.float64)

    x = normalize_vector(x_raw)
    y = normalize_vector(y_raw)
    middle = normalize_vector(x + y)
    orthmid = normalize_vector(x - y)
    x = normalize_vector(middle + orthmid)
    y = normalize_vector(middle - orthmid)
    z = normalize_vector(np.cross(x, y))
    return np.stack([x, y, z], axis=1)


def normalize_vector(value):
    norm = np.linalg.norm(value)
    if norm < 1e-8:
        norm = 1e-8
    return value / norm


def rpy_to_matrix(rpy):
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def axis_angle_to_matrix(axis, angle):
    axis = normalize_vector(np.asarray(axis, dtype=np.float64))
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def matrix_to_quat_xyzw(matrix):
    """将 3x3 旋转矩阵转换为 IsaacGym 使用的 xyzw 四元数。"""
    m = np.asarray(matrix, dtype=np.float64)
    trace = np.trace(m)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s

    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    return quat / np.linalg.norm(quat)


def matrix_to_rpy(matrix):
    """将旋转矩阵转成 URDF origin 使用的 roll, pitch, yaw。"""
    m = np.asarray(matrix, dtype=np.float64)
    pitch = np.arcsin(np.clip(-m[2, 0], -1.0, 1.0))
    cp = np.cos(pitch)
    if abs(cp) > 1e-8:
        roll = np.arctan2(m[2, 1], m[2, 2])
        yaw = np.arctan2(m[1, 0], m[0, 0])
    else:
        roll = np.arctan2(-m[1, 2], m[1, 1])
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def matrix_to_euler_xyz_for_gym(matrix):
    """
    将 rot6d 得到的旋转矩阵转为说明中 r2euler(..., type="XYZ") 对应的 RPY。
    返回值用于 baseJROLL/baseJPITCH/baseJYAW。
    """
    m = np.asarray(matrix, dtype=np.float64)
    pitch = np.arcsin(np.clip(m[0, 2], -1.0, 1.0))
    cp = np.cos(pitch)
    if abs(cp) > 1e-8:
        roll = np.arctan2(-m[1, 2], m[2, 2])
        yaw = np.arctan2(-m[0, 1], m[0, 0])
    else:
        roll = 0.0
        yaw = np.arctan2(m[1, 0], m[1, 1])
    return np.array([roll, pitch, yaw], dtype=np.float64)


def qpos33_to_gym_dof(qpos33, object_center_world):
    """
    按加载说明中的 q_transfer_o2s 规则转换 33 维手势。

    prediction_json 中的 qpos33_world_for_visualization 虽然名字里有 world，
    但前三维在本脚本里仍按“以物体中心为原点的场景坐标”理解。
    因此这里先加 object_center_world，得到 IsaacGym 世界坐标下的根平移，
    再执行 rot6d -> rpy 和 opt 关节顺序 -> Gym DOF 顺序。

    返回格式:
    [baseJX, baseJY, baseJZ, baseJROLL, baseJPITCH, baseJYAW, joints_sim_order24]
    """
    qpos33 = np.asarray(qpos33, dtype=np.float64)
    sim_translation = np.asarray(object_center_world, dtype=np.float64) + qpos33[:3]
    sim_rpy = matrix_to_euler_xyz_for_gym(robust_rotation_6d_to_matrix(qpos33[3:9]))
    opt_joint_angle = qpos33[9:]

    sim_joint_angle = np.zeros_like(opt_joint_angle)
    sim_joint_angle[:6] = opt_joint_angle[:6]
    sim_joint_angle[6:11] = opt_joint_angle[14:19]
    sim_joint_angle[11:15] = opt_joint_angle[6:10]
    sim_joint_angle[15:19] = opt_joint_angle[10:14]
    sim_joint_angle[19:24] = opt_joint_angle[19:24]
    return np.concatenate([sim_translation, sim_rpy, sim_joint_angle])


def transform_matrix(xyz=None, rpy=None):
    matrix = np.eye(4, dtype=np.float64)
    if rpy is not None:
        matrix[:3, :3] = rpy_to_matrix(rpy)
    if xyz is not None:
        matrix[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return matrix


def parse_xyz(text, default=(0.0, 0.0, 0.0)):
    if text is None:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(v) for v in text.split()], dtype=np.float64)


def resolve_package_path(filename, asset_root):
    if filename.startswith("package://"):
        rest = filename[len("package://"):]
        package, relative = rest.split("/", 1)
        return os.path.join(asset_root, "urdf", package, relative)
    if os.path.isabs(filename):
        return filename
    return os.path.join(asset_root, filename)


def read_shadowhand_description(asset_root, shadowhand_source_urdf):
    """解析原始 ShadowHand URDF，提取关节树和每个 link 的第一份 visual 几何。"""
    urdf_path = os.path.join(asset_root, shadowhand_source_urdf)
    root = ET.parse(urdf_path).getroot()

    visuals = {}
    for link in root.findall("link"):
        link_name = link.attrib["name"]
        visual = link.find("visual")
        if visual is None:
            continue

        origin = visual.find("origin")
        origin_xyz = parse_xyz(origin.attrib.get("xyz") if origin is not None else None)
        origin_rpy = parse_xyz(origin.attrib.get("rpy") if origin is not None else None)
        geometry = visual.find("geometry")
        if geometry is None:
            continue

        mesh = geometry.find("mesh")
        box = geometry.find("box")
        if mesh is not None:
            visuals[link_name] = {
                "type": "mesh",
                "filename": resolve_package_path(mesh.attrib["filename"], asset_root),
                "scale": parse_xyz(mesh.attrib.get("scale"), default=(1.0, 1.0, 1.0)),
                "origin_xyz": origin_xyz,
                "origin_rpy": origin_rpy,
            }
        elif box is not None:
            visuals[link_name] = {
                "type": "box",
                "size": parse_xyz(box.attrib["size"]),
                "origin_xyz": origin_xyz,
                "origin_rpy": origin_rpy,
            }

    joints = []
    children = {}
    joint_names = []
    for joint in root.findall("joint"):
        joint_type = joint.attrib.get("type", "fixed")
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        origin = joint.find("origin")
        axis = joint.find("axis")
        joint_info = {
            "name": joint.attrib["name"],
            "type": joint_type,
            "parent": parent,
            "child": child,
            "origin_xyz": parse_xyz(origin.attrib.get("xyz") if origin is not None else None),
            "origin_rpy": parse_xyz(origin.attrib.get("rpy") if origin is not None else None),
            "axis": parse_xyz(axis.attrib.get("xyz") if axis is not None else None, default=(1.0, 0.0, 0.0)),
        }
        joints.append(joint_info)
        children.setdefault(parent, []).append(joint_info)
        if joint_type == "revolute":
            joint_names.append(joint_info["name"])

    child_links = {joint["child"] for joint in joints}
    link_names = [link.attrib["name"] for link in root.findall("link")]
    root_links = [name for name in link_names if name not in child_links]
    root_link = root_links[0] if root_links else "forearm"
    return visuals, children, joint_names, root_link


def compute_link_transforms(children, root_link, joint_values):
    """按 URDF 关节树计算每个 link 在 hand root 坐标系下的位姿。"""
    transforms = {root_link: np.eye(4, dtype=np.float64)}
    stack = [root_link]
    while stack:
        parent = stack.pop()
        parent_tf = transforms[parent]
        for joint in children.get(parent, []):
            joint_tf = transform_matrix(joint["origin_xyz"], joint["origin_rpy"])
            if joint["type"] == "revolute":
                angle = float(joint_values.get(joint["name"], 0.0))
                rot = np.eye(4, dtype=np.float64)
                rot[:3, :3] = axis_angle_to_matrix(joint["axis"], angle)
                joint_tf = joint_tf @ rot
            child_tf = parent_tf @ joint_tf
            transforms[joint["child"]] = child_tf
            stack.append(joint["child"])
    return transforms


def make_part_urdf(part_dir, link_name, visual, mesh_frame_correction):
    """
    为一个 ShadowHand link 生成单 link 固定 URDF。
    默认把 HandModel 的 mesh 坐标修正写进 visual origin，使 Gym 外观与推理可视化一致。
    """
    os.makedirs(part_dir, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in link_name)
    urdf_path = os.path.join(part_dir, f"{safe_name}.urdf")

    origin_xyz = visual["origin_xyz"]

    geometry_xml = ""
    if visual["type"] == "mesh":
        correction = get_mesh_frame_correction(mesh_frame_correction)
        final_rpy = matrix_to_rpy(rpy_to_matrix(visual["origin_rpy"]) @ correction)
        scale = visual["scale"]
        geometry_xml = (
            f'<mesh filename="{visual["filename"]}" '
            f'scale="{scale[0]} {scale[1]} {scale[2]}"/>'
        )
    elif visual["type"] == "box":
        final_rpy = visual["origin_rpy"]
        size = visual["size"]
        geometry_xml = f'<box size="{size[0]} {size[1]} {size[2]}"/>'
    else:
        raise ValueError(f"不支持的 visual 类型: {visual['type']}")

    content = f"""<?xml version="1.0"?>
<robot name="{safe_name}_visual">
  <link name="{safe_name}">
    <visual>
      <origin xyz="{origin_xyz[0]} {origin_xyz[1]} {origin_xyz[2]}" rpy="{final_rpy[0]} {final_rpy[1]} {final_rpy[2]}"/>
      <geometry>
        {geometry_xml}
      </geometry>
      <material name="shadowhand_part">
        <color rgba="0.58 0.84 0.63 1.0"/>
      </material>
    </visual>
  </link>
</robot>
"""
    with open(urdf_path, "w", encoding="utf-8") as f:
        f.write(content)
    return urdf_path


def make_transform(position, quat_xyzw):
    pose = gymapi.Transform()
    pose.p = gymapi.Vec3(float(position[0]), float(position[1]), float(position[2]))
    pose.r = gymapi.Quat(float(quat_xyzw[0]), float(quat_xyzw[1]),
                         float(quat_xyzw[2]), float(quat_xyzw[3]))
    return pose


def create_table_from_scene(gym, sim, scene_data):
    """按照 scene_json 中的世界坐标桌面信息创建桌面。"""
    table_world = scene_data["table_world"]
    dims = table_world["dims"]
    position = table_world["position"]

    asset_options = gymapi.AssetOptions()
    asset_options.fix_base_link = True
    table_asset = gym.create_box(sim, float(dims[0]), float(dims[1]), float(dims[2]), asset_options)

    table_pose = gymapi.Transform()
    table_pose.p = gymapi.Vec3(float(position[0]), float(position[1]), float(position[2]))
    table_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
    return table_asset, table_pose


def load_part_asset(gym, sim, part_urdf):
    """加载一个单零件 visual URDF。"""
    asset_options = gymapi.AssetOptions()
    asset_options.fix_base_link = True
    asset_options.disable_gravity = True
    asset_options.collapse_fixed_joints = True
    asset_options.thickness = 0.001
    asset_options.use_mesh_materials = True
    asset_options.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
    return gym.load_asset(sim, os.path.dirname(part_urdf), os.path.basename(part_urdf), asset_options)


def load_gym_shadowhand_asset(gym, sim, asset_root, shadowhand_urdf):
    """加载带 6 自由度根节点的 ShadowHand 仿真资产。"""
    asset_options = gymapi.AssetOptions()
    asset_options.fix_base_link = True
    asset_options.disable_gravity = True
    asset_options.collapse_fixed_joints = True
    asset_options.default_dof_drive_mode = 1
    asset_options.thickness = 0.001
    asset_options.use_mesh_materials = True
    asset_options.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
    asset_options.override_com = True
    asset_options.override_inertia = True
    asset_options.vhacd_enabled = True
    asset_options.vhacd_params = gymapi.VhacdParams()
    asset_options.vhacd_params.resolution = 1000000
    return gym.load_asset(sim, asset_root, shadowhand_urdf, asset_options)


def configure_gym_shadowhand_dofs(gym, env, hand_actor, hand_asset, sim_dof_pos):
    """将 30 维 Gym DOF 写入 ShadowHand 的初始状态和 position target。"""
    dof_count = gym.get_asset_dof_count(hand_asset)
    dof_names = [gym.get_asset_dof_name(hand_asset, i) for i in range(dof_count)]
    if len(sim_dof_pos) != dof_count:
        raise ValueError(f"转换后的 DOF 维度为 {len(sim_dof_pos)}，URDF DOF 数为 {dof_count}")

    dof_props = gym.get_actor_dof_properties(env, hand_actor)
    lower, upper = [], []
    for i in range(dof_count):
        dof_props["driveMode"][i] = 1
        dof_props["stiffness"][i] = 600.0
        dof_props["damping"][i] = 20.0
        lower.append(float(dof_props["lower"][i]))
        upper.append(float(dof_props["upper"][i]))
    gym.set_actor_dof_properties(env, hand_actor, dof_props)

    dof_pos = np.asarray(sim_dof_pos, dtype=np.float32).copy()
    for i in range(dof_count):
        dof_pos[i] = np.clip(dof_pos[i], lower[i], upper[i])

    dof_state = np.zeros(dof_count, dtype=gymapi.DofState.dtype)
    dof_state["pos"] = dof_pos
    dof_state["vel"] = 0.0
    gym.set_actor_dof_states(env, hand_actor, dof_state, gymapi.STATE_ALL)
    gym.set_actor_dof_position_targets(env, hand_actor, dof_pos)

    print("\nGym ShadowHand DOF 写入结果:")
    for i, name in enumerate(dof_names):
        print(f"  {i:02d} {name:10s} = {dof_pos[i]: .6f}  limits [{lower[i]: .4f}, {upper[i]: .4f}]")
    return dof_names, dof_pos


def prepare_shadowhand_visual_parts(gym, sim, args, qpos33, object_center_world):
    """按 HandModel 方式计算 ShadowHand 各 link 位姿，并加载每个零件资产。"""
    visuals, children, joint_names, root_link = read_shadowhand_description(
        args.asset_root, args.shadowhand_source_urdf
    )
    joint_values = {name: float(value) for name, value in zip(joint_names, qpos33[9:])}
    link_transforms = compute_link_transforms(children, root_link, joint_values)

    # 纯几何方式也需要把物体中心坐标系下的手根偏移转成 Gym 世界坐标。
    global_translation = np.asarray(object_center_world, dtype=np.float64) + qpos33[:3]
    global_rotation = robust_rotation_6d_to_matrix(qpos33[3:9])

    part_records = []
    for link_name, visual in visuals.items():
        if link_name not in link_transforms:
            continue
        part_urdf = make_part_urdf(
            args.shadowhand_parts_dir, link_name, visual, args.mesh_frame_correction
        )
        part_asset = load_part_asset(gym, sim, part_urdf)

        local_tf = link_transforms[link_name]
        local_position = local_tf[:3, 3]
        local_rotation = local_tf[:3, :3]
        world_position = args.hand_scale * (global_rotation @ local_position + global_translation)
        world_rotation = global_rotation @ local_rotation
        world_quat = matrix_to_quat_xyzw(world_rotation)
        part_records.append({
            "link_name": link_name,
            "asset": part_asset,
            "pose": make_transform(world_position, world_quat),
        })

    print("\n纯几何 ShadowHand 零件位姿:")
    print(f"  root link:       {root_link}")
    print(f"  joint count:     {len(joint_names)}")
    print(f"  visual parts:    {len(part_records)}")
    print(f"  hand translation:{global_translation.tolist()}")
    print(f"  hand scale:      {args.hand_scale}")
    return part_records


def add_lights(gym, sim):
    gym.set_light_parameters(sim, 0, gymapi.Vec3(0.7, 0.7, 0.7), gymapi.Vec3(0.3, 0.3, 0.3), gymapi.Vec3(1, 1, 1))
    gym.set_light_parameters(sim, 1, gymapi.Vec3(0.6, 0.6, 0.6), gymapi.Vec3(0.2, 0.2, 0.2), gymapi.Vec3(-1, -1, 1))
    gym.set_light_parameters(sim, 2, gymapi.Vec3(0.4, 0.4, 0.4), gymapi.Vec3(0.2, 0.2, 0.2), gymapi.Vec3(0, 1, 1))


def main():
    args = parse_args()
    scene_data = load_json(args.scene_json)
    pred_data = load_json(args.prediction_json)

    qpos_all = pred_data["qpos33_world_for_visualization"]
    if args.sample_index < 0 or args.sample_index >= len(qpos_all):
        raise IndexError(f"sample_index {args.sample_index} 超出范围，候选数量为 {len(qpos_all)}")

    qpos33 = np.asarray(qpos_all[args.sample_index], dtype=np.float64)
    if qpos33.shape[0] != 33:
        raise ValueError(f"qpos33 长度应为 33，实际为 {qpos33.shape[0]}")

    object_center_world = np.asarray(scene_data["object_point_cloud_center_world"], dtype=np.float64)
    hand_offset_object_centered = qpos33[:3]
    hand_position_world = object_center_world + hand_offset_object_centered
    sim_dof_pos = qpos33_to_gym_dof(qpos33, object_center_world)

    print("使用推理结果:")
    print(f"  prediction_json: {args.prediction_json}")
    print(f"  sample_index:    {args.sample_index}")
    print(f"  hand_mode:       {args.hand_mode}")
    print(f"  mesh 修正:        {args.mesh_frame_correction}")
    print(f"  物体中心(世界系): {object_center_world.tolist()}")
    print(f"  qpos33 字段:      qpos33_world_for_visualization")
    print(f"  手根偏移(物体中心系): {hand_offset_object_centered.tolist()}")
    print(f"  手根位置(Gym世界系):  {hand_position_world.tolist()}")
    print(f"  Gym rpy XYZ:     {sim_dof_pos[3:6].tolist()}")

    gym = gymapi.acquire_gym()
    sim_params = make_sim_params()
    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
    if sim is None:
        raise RuntimeError("无法创建 IsaacGym simulation")

    table_asset, table_pose = create_table_from_scene(gym, sim, scene_data)
    object_asset, _object_fn = load_object_asset(
        gym, sim, args.asset_root, args.object_yaml, args.object_index
    )
    if args.hand_mode == "gym":
        movable_urdf = ensure_movable_shadowhand_urdf(
            args.asset_root,
            args.shadowhand_source_urdf,
            args.shadowhand_movable_urdf,
            args.mesh_frame_correction,
        )
        shadowhand_asset = load_gym_shadowhand_asset(gym, sim, args.asset_root, movable_urdf)
        shadowhand_parts = None
    else:
        shadowhand_asset = None
        shadowhand_parts = prepare_shadowhand_visual_parts(gym, sim, args, qpos33, object_center_world)

    viewer = None
    if not args.headless:
        viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        if viewer is None:
            print("警告：无法创建 viewer 窗口")

    spacing = 1.2
    env = gym.create_env(
        sim,
        gymapi.Vec3(-spacing, -spacing, 0.0),
        gymapi.Vec3(spacing, spacing, spacing),
        1,
    )

    table_actor = gym.create_actor(env, table_asset, table_pose, "table", 0, -1, 0)

    object_pose_data = scene_data["object_pose"]
    object_pose = make_transform(object_pose_data["position"], object_pose_data["quat_xyzw"])
    object_actor = gym.create_actor(env, object_asset, object_pose, "object", 0, -1, 2)

    if args.hand_mode == "gym":
        hand_pose = make_transform([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        hand_actor = gym.create_actor(env, shadowhand_asset, hand_pose, "shadowhand", 0, -1, 1)
        configure_gym_shadowhand_dofs(gym, env, hand_actor, shadowhand_asset, sim_dof_pos)
    else:
        for part_index, part in enumerate(shadowhand_parts):
            gym.create_actor(
                env,
                part["asset"],
                part["pose"],
                f"shadowhand_{part['link_name']}",
                0,
                -1,
                1,
            )
    gym.prepare_sim(sim)
    add_lights(gym, sim)

    # 先推进几帧，让 viewer 同步。
    for _ in range(5):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        if viewer is not None:
            gym.step_graphics(sim)
            gym.draw_viewer(viewer, sim, False)
            gym.sync_frame_time(sim)

    if viewer is not None:
        cam_target = gymapi.Vec3(float(object_center_world[0]), float(object_center_world[1]), float(object_center_world[2]))
        cam_pos = gymapi.Vec3(float(object_center_world[0] + 0.7),
                              float(object_center_world[1] - 0.9),
                              float(object_center_world[2] + 0.6))
        gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)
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

    if viewer is not None:
        gym.destroy_viewer(viewer)
    gym.destroy_sim(sim)


if __name__ == "__main__":
    main()
