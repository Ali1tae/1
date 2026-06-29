# 六方向力稳定性测试 — 技术交接文档


## 0. 快速开始

**这个系统做什么：** 在机器人抓取完成后，对已抓起的物体施加 6 个方向的恒定外力（±X, ±Y, ±Z），测试抓握是否稳定。输出每方向的稳定率。

**移植你需要的：**
1. 在你的 PPO runner（`ResidualPPO` 或等价类）中，新增 `_run_force_stability_test()` 方法
2. 在你的训练入口脚本中，把命令行参数传给 runner
3. 你的 env 必须暴露以下属性（见 §2）

**如果你用的不是 `ResidualPPO`：** 本文档的 Phase 1（抓握）和 Phase 3（施力）都是独立可移植的。Phase 1 就是你的正常 rollout 逻辑，Phase 3 只需要 `env.gym.simulate()` 和 `env.gym.apply_rigid_body_force_tensors()`。

---

## 1. 系统架构

### 1.1 调用链

```
train_tilted_hand_only_reslearn.py
  └── runner.run()
        ├── if force_stability_test=False → _run_test()         ← 原版测试，不受影响
        └── if force_stability_test=True  → _run_force_stability_test()  ← 本系统
              ├── Phase 1: 抓握（和 _run_test 一样）
              ├── Phase 2: 识别成功的 env
              ├── Phase 3: 施力（手冻结 + 外力）
              └── Phase 4: 稳定性判定
```

### 1.2 你的 env 必须暴露的属性和方法

移植前确保你的 env（或其父类）有以下接口。名字不必完全一致，但功能需要等价。

| 属性/方法 | 我们的名字 | 说明 |
|-----------|-----------|------|
| 重置 | `env.reset_idx(env_ids)` | 重置指定 env 到初始状态，返回 `{"obs": obs_tensor}` |
| 物理步 | `env.gym.simulate(env.sim)` | Isaac Gym 单次物理推进 |
| 施力 API | `env.gym.apply_rigid_body_force_tensors(sim, forces, None, gymapi.ENV_SPACE)` | Isaac Gym GPU 外力 |
| 关节目标 | `env.cur_targets` | `[num_envs, num_dofs]` 当前 PD 目标位置 |
| 关节前目标 | `env.prev_targets` | `[num_envs, num_dofs]` 上一步 PD 目标位置 |
| 所有 DOF 索引 | `env.robot_dof_indices` | tensor/list，所有机器人关节索引 |
| 最大步数 | `env.max_episode_length` | int，episode 最大步数 |
| decimation | `env.decimation` | int，每个控制步内的物理子步数 |
| 成功标记 | `env.successes` | `[num_envs]` 0/1 标记物体是否被举起 |
| 碰撞标记 | `env.has_hit_table` | `[num_envs]` bool，手是否碰到桌面 |
| 物体位置 | `env.object_pos` | `[num_envs, 3]` 物体 XYZ |
| 桌面高度 | `env.table_heights` | `[num_envs]` 每 env 的桌面 Z 坐标 |
| 物体全局 index | `env.object_indices` | `[num_envs]` Isaac Gym actor index |
| 刚体数量 | `env.num_bodies` | int，每个 env 的总 rigid body 数 |
| 刚体状态 | `env.rigid_body_states` | `[num_envs, num_bodies, 13]` |
| actor 状态 | `env.root_state_tensor` | `[total_actors, 13]` pos+quat+vel |
| 重置标记 | `env.reset_buf` | `[num_envs]` |
| 进度 | `env.progress_buf` | `[num_envs]` |
| 策略推理 | 你的 policy forward | 获取 baseline + residual 动作 |
| 生成轨迹 | `env.generate_residual_reaching_plan_idx(...)` | 生成 reaching plan（非必须，可替换） |
| 参考动作 | `env.compute_reference_actions()` | 每步的参考动作（非必须，可替换） |
| 环境列表 | `env.envs` | `list[env_ptr]`，Isaac Gym env 句柄列表 |
| gym api | `env.gym` | Isaac Gym API 对象 |
| 是否可视化 | `env.headless` / `env.force_render` | 控制渲染的 bool |
| **施力** | | |
| gymtorch | `from isaacgym import gymtorch` | tensor unwrap |
| gymapi | `from isaacgym import gymapi` | 常量 |

### 1.3 六个方向

```
+X, -X, +Y, -Y, +Z（上）, -Z（下）
```

`ENV_SPACE` 坐标系 = 世界坐标系（在 Isaac Gym 中）。


## 2. 移植步骤

### Step 1: 在 runner `__init__` 加参数

```python
def __init__(self, ...,
             force_stability_test=False,   # 开关
             force_magnitude=0.5,          # 加速度 m/s²
             force_test_steps=30,          # 施力步数
             force_test_rounds=5,          # 轮数
             force_displacement_threshold=0.15,  # 位移阈值 m
             force_height_threshold=0.05,        # 高度阈值 m
             force_object_mass=0.5,        # 物体质量 kg
             **kwargs):
    # 存储所有参数到 self
    self.force_stability_test = force_stability_test
    self.force_magnitude = force_magnitude
    # ...
```

### Step 2: 在 `run()` 加分支

```python
def run(self):
    if self.is_testing:
        if self.force_stability_test:
            return self._run_force_stability_test()
        return self._run_test()
    # ...
```

### Step 3: 实现 `_run_force_stability_test()`

完整流程见 §3。核心逻辑约 250 行。

### Step 4: 入口脚本传参

```python
runner = YourRunner(
    ...,
    force_stability_test=cfg.get("force_stability_test", False),
    force_magnitude=cfg.get("force_magnitude", 0.5),
    # ...
)
```

### Step 5: 测试

```bash
# 启动命令
python your_train_script.py test=True +force_stability_test=True +force_magnitude=200 ...
```

### 移植检查清单

- [ ] env 暴露了 §1.2 的所有属性
- [ ] runner `__init__` 接受 force_* 参数
- [ ] runner `run()` 有 `force_stability_test` 分支
- [ ] 实现了 `_run_force_stability_test()`
- [ ] 训练入口传参
- [ ] 测试：`test=True +force_stability_test=True` 能跑通
- [ ] 测试：不加 `+force_stability_test` 时原功能不受影响


## 3. `_run_force_stability_test()` 逐段详解

### 3.0 初始化

```python
def _run_force_stability_test(self):
    env = self.vec_env
    env_ids = torch.arange(env.num_envs, device=self.device)

    # 定义 6 个方向，乘以 force_magnitude = 加速度向量
    directions = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    accel_vectors = torch.tensor(directions) * self.force_magnitude  # [6, 3]

    object_mass = 0.5  # 或从配置读取

    # 累积统计
    per_dir_stable = [0] * 6
    per_dir_total = [0] * 6
    per_dir_round_rates = [[] for _ in range(6)]
```

### 3.1 Phase 1 — 抓握（完全复用你现有的 rollout）

```python
for round_idx in range(self.force_test_rounds):
    for dir_idx in range(6):
        dir_name = ["+X","-X","+Y","-Y","+Z","-Z"][dir_idx]

        # === 下面这段 = 你的正常 rollout 逻辑，一个字都不用改 ===
        obs = env.reset_idx(env_ids)["obs"]
        states = env.get_state()
        # 加载 policy，生成轨迹（用你现有的方式）
        baseline_actions = self._baseline_actions(obs, states)
        residual_actions = self.actor_critic(obs, states, inference=True)
        env.generate_residual_reaching_plan_idx(...)
        for step in range(env.max_episode_length):
            env_action = env.compute_reference_actions()
            env.step(env_action)
        # === 抓握完成 ===
```

**移植要点：** 如果你的 rollout 方式不同，替换为你的即可。

### 3.2 Phase 2 — 识别成功的 env

```python
        # 需要排除手碰到桌面的 env
        success_mask = (env.successes > 0.5) & (~env.has_hit_table)
        num_success = int(success_mask.sum().item())
        if num_success == 0:
            continue  # 没有成功抓取，跳过

        # 记录抓取完成时的物体位置和高度（用于后续稳定性检查）
        grasped_object_pos = env.object_pos.clone()
        table_h = env.table_heights.clone()
```

**移植要点：** 你的 `successes` 和 `has_hit_table` 可能叫不同名字。

### 3.3 Phase 3 — 施力（核心，需要仔细移植）

**3.3a — 防 auto-reset**

```python
        saved_max_len = env.max_episode_length
        env.max_episode_length = int(env.progress_buf.max().item()) \
                                 + self.force_test_steps + 10
        env.reset_buf[:] = 0   # 每步还要清零
```
**目的：** `progress_buf` 不会触发 episode 自动结束。

**3.3b — 手部冻结**

```python
        # 保存当前关节目标位置，力测试期间不变
        locked_targets = env.cur_targets[:, env.robot_dof_indices].clone()
        env.prev_targets[:, env.robot_dof_indices] = locked_targets
```
**目的：** PD 控制器始终指向同一目标（用 `cur_targets == prev_targets` 实现），手不执行任何新动作。不调用 `compute_reference_actions()`。

**3.3c — 计算外力**

```python
        from isaacgym import gymapi

        accel = accel_vectors[dir_idx]              # [3]  加速度
        applied_force = accel * object_mass         # [3]  F = m*a (牛顿)
```

**3.3d — 找到物体的 rigid body index（关键）**

Isaac Gym 的 `apply_rigid_body_force_tensors` 需要一个 `[num_envs, num_bodies, 3]` 的力张量，每个 env 的每个 body 一个力向量。我们只在物体 body 上施加非零力。

每个 env 内的 body 是按创建顺序排列的（robot → object → table → ...），但 body 的 local index 取决于前面的 body 数量。我们用**位置匹配**找到它：

```python
        obj_body_local_idx = 0
        obj_pos_0 = env.object_pos[0]  # 第一个 env 的物体位置
        for b_idx in range(env.num_bodies):
            body_pos = env.rigid_body_states[0, b_idx, :3]
            if torch.allclose(body_pos, obj_pos_0, atol=0.01):
                obj_body_local_idx = b_idx
                break
```

**移植要点：** 如果你的 env 存了 `self.object_rb_handle` 或 `self.object_body_index`（像 shadow_hand.py 那样有 `object_rb_handles`），直接用那个。位置匹配是 fallback。

**3.3e — 构建力张量**

```python
        rb_forces = torch.zeros((env.num_envs, env.num_bodies, 3),
                                dtype=torch.float32, device=self.device)
        rb_forces[:, obj_body_local_idx, :] = applied_force.unsqueeze(0)
```

**3.3f — 物理步循环**

```python
        for step_k in range(self.force_test_steps):
            env.reset_buf[:] = 0

            # Isaac Gym 每个控制步有 decimation 个子步
            for sub_k in range(env.decimation):
                # 施加外力（只影响下一个 simulate）
                env.gym.apply_rigid_body_force_tensors(
                    env.sim,
                    gymtorch.unwrap_tensor(rb_forces),
                    None,                     # 不施加扭矩
                    gymapi.ENV_SPACE,         # 环境坐标系
                )
                # 保持关节目标不变（手冻结）
                env.gym.set_dof_position_target_tensor(
                    env.sim,
                    gymtorch.unwrap_tensor(env.cur_targets),
                )
                # 物理步
                env.gym.simulate(env.sim)

            # 每控制步后刷新 tensor（读取最新物理状态）
            env.gym.refresh_actor_root_state_tensor(env.sim)
            env.gym.refresh_dof_state_tensor(env.sim)
            env.gym.refresh_rigid_body_state_tensor(env.sim)
            env.progress_buf += 1
```

**移植要点：**
- 必须每 substep 重新调 `apply_rigid_body_force_tensors`，PhysX 在 simulate 后会清零外力
- 必须每控制步调 `refresh_*_tensor`，否则 tensor 是 stale 的
- `gymtorch.unwrap_tensor` 给 GPU tensor 返回底层指针，API 要求
- 这里绕过 `env.step()`（不调 `pre_physics_step` 和 `compute_reward`），保护环境状态

**3.3g — 速度 clamp（防崩溃）**

力太大时物体速度会爆炸，PhysX 接触求解器会 illegal memory access。限制速度到 20 m/s：

```python
            obj_vel = env.root_state_tensor[env.object_indices, 7:10]
            vel_mag = torch.norm(obj_vel, dim=-1, keepdim=True)
            scale = torch.where(vel_mag > 20.0, 20.0 / (vel_mag + 1e-6),
                                torch.ones_like(vel_mag))
            env.root_state_tensor[env.object_indices, 7:10] = obj_vel * scale
```

**移植要点：** 如果你的物体质量特别大或特别小，调整 20.0 这个阈值。

### 3.4 Phase 4 — 稳定性判定

```python
        # 读取施力后的物体位置
        env.gym.refresh_actor_root_state_tensor(env.sim)
        object_pos_after = env.root_state_tensor[env.object_indices, 0:3]

        # 双条件判定
        still_lifted      = object_pos_after[:, 2] > (table_h + 0.05)
        displacement      = torch.norm(object_pos_after - grasped_object_pos, dim=-1)
        small_displacement = displacement < 0.15
        stable = still_lifted & small_displacement

        # 只在成功抓握的 env 上统计
        stable_in_success = int((stable & success_mask).sum().item())
```

**移植要点：** 可以根据你的需求调整阈值。

### 3.5 记录与汇总

```python
        # 每轮每方向记录
        per_dir_stable[dir_idx] += stable_in_success
        per_dir_total[dir_idx] += num_success
        per_dir_round_rates[dir_idx].append(stable_in_success / max(num_success, 1))

# 最终汇总（所有轮结束后）
import statistics
for dir_idx in range(6):
    total = per_dir_total[dir_idx]
    stable = per_dir_stable[dir_idx]
    rate = stable / max(total, 1)
    round_rates = per_dir_round_rates[dir_idx]
    if len(round_rates) > 1:
        mean_r = statistics.mean(round_rates)
        std_r = statistics.stdev(round_rates)
        print(f"  {name}: {stable}/{total} = {rate:.3f}  ({mean_r:.3f} ± {std_r:.3f})")

# 总体
all_total = sum(per_dir_total)
all_stable = sum(per_dir_stable)
all_rates = [r for rates in per_dir_round_rates for r in rates]
print(f"  Average: {all_stable}/{all_total} = {avg:.3f}  ({mean(all_rates):.3f} ± {stdev(all_rates):.3f})")
```


## 4. 施力大小参考

`force_magnitude` = 加速度 (m/s²)。实际力 `F = magnitude × object_mass`。

| force_magnitude | 加速度 | 实际力 (mass=0.5kg) | 预期稳定率 (Q1模型) |
|-----------------|--------|---------------------|-------------------|
| 200 | 200 m/s² | 100 N | ~87% |
| 400 | 400 m/s² | 200 N | ~77% |
| 600 | 600 m/s² | 300 N | ~70% |
| 800 | 800 m/s² | 400 N | ~64% |
| 1000 | 1000 m/s² | 500 N | ~58% |


## 5. 开发过程中踩过的坑

### 5.1 不要用 `env.step()` 推进力测试的物理步
`env.step()` 会调用 `pre_physics_step`（覆盖关节目标）和 `compute_reward`（污染 success 状态）。直接调用 `simulate()` + 手动 `refresh_*_tensor`。

### 5.2 不要直接改 `root_state_tensor` 的 velocity
`root_state_tensor` 是 wrapped tensor，simulate 后不会自动同步。用 `+= dv` 会导致抖动（因为你在对 stale 的速度做增量）。

### 5.3 必须每 substep 重新调 `apply_rigid_body_force_tensors`
PhysX 的 `apply_rigid_body_force_tensors` 只影响下一个 `simulate()`，之后被清零。每个 substep 都要调。

### 5.4 必须手动物体速度 clamp
力 > 300N 时物体速度可能超过 50 m/s，导致 `PxgCudaDeviceMemoryAllocator fail` 崩溃（PhysX 接触求解器溢出）。

### 5.5 物体 body index 不要用 `object_indices` 算
`object_indices` 是全局 actor index，`apply_rigid_body_force_tensors` 的 body index 是每个 env 内的 local index。用位置匹配或提前在 env 中存 `object_rb_handle`。

### 5.6 不要做 snapshot/restore
早期尝试在 6 个方向间恢复环境状态（`root_state_tensor[:] = saved`），但 `compute_reward` 等内部状态（tracking reference, reaching plan）无法恢复，导致下一轮 reset 失败。**每方向独立跑完整抓取**是最可靠的。

### 5.7 必须临时增大 `max_episode_length`
否则抓取完成时 `progress_buf >= max_episode_length` 会触发 auto-reset，reset_idx 会把物体放回桌面。

### 5.8 每控制步都要 `reset_buf[:] = 0`
即使用了扩展的 `max_episode_length`，`compute_reward` 内部仍可能设置 `reset_buf`。

### 5.9 要加调试输出
每步输出 displacement、velocity、obj_z 对调试力的大小和物理行为非常有用。可以加开关控制（如只输出 step 1/15/30）。


## 6. API 参考

### 6.1 `apply_rigid_body_force_tensors`

```python
gym.apply_rigid_body_force_tensors(
    sim: SimHandle,
    rigid_body_force_tensor: ctypes pointer,  # unwrap(rb_forces)
    rigid_body_torque_tensor: ctypes pointer or None,
    space: gymapi.Space,  # LOCAL_SPACE or ENV_SPACE
)
```

- `rigid_body_force_tensor`: `[num_envs, num_bodies, 3]` float32 GPU tensor
- 每个 env 内每个 body 对应一个 `[Fx, Fy, Fz]` 力向量
- 施加一次，下一个 `simulate()` 生效，之后清零
- `ENV_SPACE` = 世界/环境坐标系

### 6.2 `refresh_actor_root_state_tensor`

```python
gym.refresh_actor_root_state_tensor(sim)
```
从 GPU 同步所有 actor 的位置/速度到 `root_state_tensor`。每控制步后调用。

### 6.3 `set_dof_position_target_tensor`

```python
gym.set_dof_position_target_tensor(sim, unwrap(targets))
```
设置 PD 控制器的目标位置。`targets`: `[num_envs, num_dofs]` float32。


## 7. 最小移植示例

如果你不想完整移植所有功能，这是最小可行版本（无 std 统计，无调试输出，无速度 clamp）：

```python
def _run_force_stability_minimal(self):
    env = self.vec_env
    env_ids = torch.arange(env.num_envs, device=self.device)
    directions = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
    force = self.force_magnitude * 0.5  # F = m * a
    accels = torch.tensor(directions, device=self.device) * self.force_magnitude

    from isaacgym import gymapi, gymtorch

    for round_idx in range(self.force_test_rounds):
        for di, dn in enumerate(["+X","-X","+Y","-Y","+Z","-Z"]):
            # ---- 抓握（替换为你的 rollout） ----
            obs = env.reset_idx(env_ids)["obs"]
            # ... 你的策略推理和 trajectory generation ...
            for _ in range(env.max_episode_length):
                env.step(compute_actions())

            success_mask = (env.successes > 0.5) & ~env.has_hit_table
            if success_mask.sum() == 0: continue

            # ---- 冻结手 + 施力 ----
            saved_ml = env.max_episode_length
            env.max_episode_length = env.progress_buf.max().item() + self.force_test_steps + 10
            # 冻结所有关节
            env.prev_targets[:, env.robot_dof_indices] = env.cur_targets[:, env.robot_dof_indices].clone()

            # 找物体 body：遍历匹配位置
            obj_bi = 0
            for bi in range(env.num_bodies):
                if torch.allclose(env.rigid_body_states[0, bi, :3], env.object_pos[0], atol=0.01):
                    obj_bi = bi; break

            rb_f = torch.zeros(env.num_envs, env.num_bodies, 3, device=self.device)
            rb_f[:, obj_bi, :] = (accels[di] * 0.5).unsqueeze(0)  # F = m*a

            table_h = env.table_heights.clone()
            obj_before = env.object_pos.clone()

            for _ in range(self.force_test_steps):
                env.reset_buf[:] = 0
                for _ in range(env.decimation):
                    env.gym.apply_rigid_body_force_tensors(env.sim, gymtorch.unwrap_tensor(rb_f), None, gymapi.ENV_SPACE)
                    env.gym.set_dof_position_target_tensor(env.sim, gymtorch.unwrap_tensor(env.cur_targets))
                    env.gym.simulate(env.sim)
                env.gym.refresh_actor_root_state_tensor(env.sim)
                env.gym.refresh_dof_state_tensor(env.sim)
                env.gym.refresh_rigid_body_state_tensor(env.sim)
                env.progress_buf += 1

            env.max_episode_length = saved_ml

            # ---- 判定 ----
            env.gym.refresh_actor_root_state_tensor(env.sim)
            pos = env.root_state_tensor[env.object_indices, 0:3]
            stable = (pos[:,2] > table_h + 0.05) & (torch.norm(pos - obj_before, dim=-1) < 0.15)
            n_stable = (stable & success_mask).sum().item()
            print(f"  {dn}: {n_stable}/{success_mask.sum().item()} = {n_stable/success_mask.sum().item():.3f}")
```
