这个项目里有两种“使用 33 维信号添加 ShadowHand”的方式：一种是纯几何/可视化的 `HandModel`，另一种是 Isaac Gym 仿真里的 DOF action。

**1. HandModel / 可视化 / 碰撞检测**

核心入口是 [utils/handmodel.py](/mnt/data01/data_zzl/code/grasp/DGA_mine/utils/handmodel.py:240)：

```python
hand_model.update_kinematics(q)
```

如果 `q` 是 33 维：

```text
q = [translation(3), rot6d(6), joints(24)]
```

代码会这样拆：

```python
self.global_translation = q[:, :3]
self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(q[:, 3:9])
self.current_status = self.robot.forward_kinematics(q[:, 9:])
```

然后所有手部 mesh 点会被这样放到场景里：

```python
mesh_world = global_rotation @ mesh_fk + global_translation
```

所以在可视化和几何检测里，33 维信号的作用是：

```text
前三维：整只手根 frame 平移
中间六维：整只手根 frame 旋转
后 24 维：ShadowHand 关节角
```

例如 [scripts/grasp_gen_ur/test.py](/mnt/data01/data_zzl/code/grasp/DGA_mine/scripts/grasp_gen_ur/test.py:176) 中碰撞检测就是：

```python
hand_model.update_kinematics(q=torch.tensor(i_qpos, device=args.device))
hand_surface_points = hand_model.get_surface_points()
```

你的 `scene_setup_pregrasp_world.html` 也是这条路线。

**2. Isaac Gym 仿真环境**

仿真任务在 [envs/tasks/grasp_test_force_shadowhand.py](/mnt/data01/data_zzl/code/grasp/DGA_mine/envs/tasks/grasp_test_force_shadowhand.py:454) 里把 33 维 `opt_q` 转成 Isaac Gym 的 DOF 顺序：

```python
def q_transfer_o2s(self, opt_q):
    opt_translation = opt_q[:, :3]
    opt_rotation = opt_q[:, 3:9]
    opt_joint_angle = opt_q[:, 9:]
```

然后：

```python
rot_matrix = robust_compute_rotation_matrix_from_ortho6d(opt_rotation)
sim_rpy = r2euler(rot_matrix, type="XYZ")
```

再把 24 维关节按仿真资产的 DOF 顺序重排：

```python
sim_joint_angle[:, :6] = opt_joint_angle[:, :6]
sim_joint_angle[:, 6:11] = opt_joint_angle[:, 14:19]
sim_joint_angle[:, 11:15] = opt_joint_angle[:, 6:10]
sim_joint_angle[:, 15:19] = opt_joint_angle[:, 10:14]
sim_joint_angle[:, 19:24] = opt_joint_angle[:, 19:24]
```

最后拼成仿真 action：

```python
pos_action = torch.cat([sim_translation, sim_rpy, sim_joint_angle], dim=1)
```

也就是 Isaac Gym 里用的是：

```text
[根平移3维, 根旋转rpy3维, 重排后的关节角24维]
```

再通过：

```python
self.gym.set_dof_position_target_tensor(...)
```

设置 ShadowHand。

**对你当前输出该用哪个字段**

如果要在这个项目的 HandModel 或 Isaac Gym 里加载，一般应该用：

```json
qpos33_world_for_visualization
```

因为它的前三维已经是 `hand_model` / 仿真根 frame 可直接使用的平移。

流程是：

```text
qpos33_world_for_visualization
-> translation = q[:3]
-> rot6d = q[3:9]
-> joints = q[9:]
```

如果进 Isaac Gym，还需要：

```text
rot6d -> rpy
joints 按 q_transfer_o2s 里的规则重排
```

一句话：这个项目把 33 维信号当成 ShadowHand 根位姿 + 24 个关节角来使用。可视化直接用 33 维；仿真要把 rot6d 转 rpy，并重排关节顺序。



## 33维信号如何转换应用在 gym 仿真环境中

**区别**

`HandModel` 是纯几何/运动学模型。它吃的是项目内部的 33 维表示：

```text
[hand_base_translation(3), hand_base_rot6d(6), joints_opt_order(24)]
```

它会直接做：

```python
global_translation = q[:, :3]
global_rotation = rot6d_to_matrix(q[:, 3:9])
FK(q[:, 9:])
```

所以 `HandModel` 适合：

```text
可视化
碰撞检测
表面点采样
掌心朝向/桌面引导
```

而 Isaac Gym 里的 ShadowHand 是仿真资产。它不直接吃这个 33 维格式，而是吃 Gym asset 的 DOF target：

```text
[root_translation(3), root_rpy(3), joints_sim_order(24)]
```

也就是说 Gym 需要：

```text
rot6d -> rpy
项目内部关节顺序 -> Gym DOF 关节顺序
```

**是否通用？**

不完全通用。

同一个 33 维信号可以作为源数据，但不能原封不动直接塞给 Gym。原因有两个：

1. `rot6d` 不是 Gym 的根旋转格式  
   Gym 这里用的是 RPY：

```python
rot_matrix = robust_compute_rotation_matrix_from_ortho6d(opt_rotation)
sim_rpy = r2euler(rot_matrix, type="XYZ")
```

2. 24 维关节顺序不同  
   项目内部顺序和 Gym DOF 顺序不一致，需要重排：

```python
sim_joint_angle[:, :6] = opt_joint_angle[:, :6]
sim_joint_angle[:, 6:11] = opt_joint_angle[:, 14:19]
sim_joint_angle[:, 11:15] = opt_joint_angle[:, 6:10]
sim_joint_angle[:, 15:19] = opt_joint_angle[:, 10:14]
sim_joint_angle[:, 19:24] = opt_joint_angle[:, 19:24]
```

这个转换已经写在：

```python
envs/tasks/grasp_test_force_shadowhand.py
```

里的：

```python
q_transfer_o2s(self, opt_q)
```

**你现在的 33 维该怎么在 Gym 中使用**

你应该用输出 JSON 里的：

```json
qpos33_world_for_visualization
```

不要用 `qpos33_object_centered` 直接进 Gym。

然后按 `q_transfer_o2s()` 转换：

```python
opt_q = torch.tensor(qpos33_world_for_visualization, device=device).float()

sim_q = q_transfer_o2s(opt_q)
```

转换后的 `sim_q` 格式是：

```text
[translation(3), rpy(3), sim_joint_order(24)]
```

然后才能作为 Gym 的 DOF position target / 初始 DOF 状态。

核心流程：

```text
qpos33_world_for_visualization
    ↓
translation = q[:, :3]
rot6d = q[:, 3:9]
joints_opt_order = q[:, 9:]
    ↓
rot6d -> rotation matrix -> rpy
joints_opt_order -> joints_sim_order
    ↓
sim_q = [translation, rpy, joints_sim_order]
    ↓
Gym set_dof_position_target_tensor / set_actor_dof_states
```

一句话：`HandModel` 用项目内部 33 维；Gym 用转换后的 30 维 DOF action。你的推理结果先取 `qpos33_world_for_visualization`，再经过 `q_transfer_o2s()` 才能给 Gym。