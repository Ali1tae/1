# Q1 抓取质量奖励 — 技术交接文档


## 0. 快速开始

**Q1 是什么：** 一个基于 wrench（力-力矩空间）的力闭合质量（force-closure quality）指标，作为 RL 训练的辅助奖励，引导策略学习更稳定的抓取。

**数学本质：** 评估手部接触力在 wrench 空间中的分布质量。好的抓取 = 接触力在 6 个 wrench 方向都均匀分布（高 isotropy）+ 力方向对跖（高 antipodal）。

**Q1 越高 → 抓取越像"力闭合" → 抗外力干扰能力越强。**

```
Q1 = 0.4 × isotropy + 0.15 × contact_frac + 0.1 × energy + 0.35 × antipodal
```

**值域：** 0~1（近似）。实测训练后约 0.06~0.10。

**效果：** Q1 训练的模型在 100~500N 六方向力测试中，稳定率比无 Q1 模型高 3%~10%（力越大优势越明显）。


## 1. 系统架构

### 1.1 调用链

```
env.step()
  └── post_physics_step()
        ├── refresh_net_contact_force_tensor()   ← 每步刷新接触力
        ├── compute_observations()
        └── compute_reward()
              ├── reward_binary()                 ← 基础奖励：success=0/1
              ├── if q1_enabled:                  ← Q1 奖励！
              │     _compute_q1()
              │         reward += Q1 × q1RewardScale
              └── extras["q1"] = q1               ← log 记录

residual_ppo.run()
  └── step() 返回 reward = success + Q1×scale   ← PPO 训练使用
```

### 1.2 文件清单

| 文件 | 作用 | 行号 |
|------|------|------|
| `new_RotRL/tilted_hand_only_grasp.py` | **全部 Q1 代码**（配置、初始化、计算、reward 集成） | 81-726 |
| `tasks/task/grasp.yaml` | Q1 开关与超参数 | 56-58 |
| `new_RotRL/residual_ppo.py` | PPO 使用含 Q1 的 reward（无需修改） | 403 |

### 1.3 你的 env 必须暴露的属性和方法

移植前确保你的 env 有以下接口：

| 属性 | 说明 |
|------|------|
| `self.object_pos` | `[num_envs, 3]` 物体世界坐标 |
| `self.object_rot` | `[num_envs, 4]` 物体旋转（w,x,y,z 四元数） |
| `self.rigid_body_states` | `[num_envs, num_bodies, 13]` 所有刚体状态 |
| `self.successes` | `[num_envs]` 0/1 成功标记 |
| `self.rew_buf` | `[num_envs]` 奖励缓冲区 |
| `self.extras` | dict，存储 Q1/collision 等统计值 |
| `self.num_envs` | int |
| `self.device` | torch device |
| `self.object_fns` | `list[str]` 所有物体的 URDF 路径列表 |
| `self.asset_root` | str，assets 根目录 |
| `self._robot_body_dict` | `dict[str, int]` 机器人 rigid body 名称 → 索 引 |
| `self.gym` | Isaac Gym API |
| `self.sim` | Isaac Gym sim handle |
| **接触力** | |
| `self.gym.acquire_net_contact_force_tensor(sim)` | 获取接触力张量 |
| `self.gym.refresh_net_contact_force_tensor(sim)` | 刷新接 触力 |
| `gymtorch.wrap_tensor(_cf).view(num_envs, -1, 3)` | 包装为 tensor |


## 2. 移植步骤

### Step 1: 加 yaml 开关

在 `tasks/task/grasp.yaml` 或对应配置文件中加：

```yaml
  q1Enabled: false              # 默认关闭
  q1RewardScale: 1.0            # Q1 在 reward 中的权重
  q1VerticalOnly: false         # true → Q1 只看法向力的 Z 分量
```

### Step 2: env `__init__` 读取配置

```python
self.q1_enabled = env_cfg.get("q1Enabled", False)
self.q1_reward_scale = env_cfg.get("q1RewardScale", 1.0)
self.q1_vertical_only = env_cfg.get("q1VerticalOnly", False)
self._q1_env_obj_pts = None      # 延迟初始化
self._q1_env_obj_norms = None
self._num_q1_obj_points = 256    # 每个物体的采样点数
```

### Step 3: 定义手部接触刚体列表

这就是你手部的所有可能接触物体的 rigid body 名称（从 URDF 中获取）：

```python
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
```

**移植要点：** 你的手部可能用不同的 body 名称。关键是要包含所有可能与物体接触的表面（手掌 + 指节 + 指尖）。数量 20~25 个即可。

### Step 4: 初始化接触力 tensor 和物体表面

在 env 初始化完成（`_create_envs` 后）调用：

```python
if self.q1_enabled:
    self._init_q1_contact_and_surfaces()
```

这个方法做三件事（详见 §3.2~3.4）：
1. 获取接触力 tensor 并包装
2. 从 `_robot_body_dict` 中查找 Q1_CONTACT_BODY_NAMES 对应的 index
3. 为每个物体加载表面采样点云（256 点 + 法向量）

### Step 5: 每步刷新接触力

在 `post_physics_step` 开头加：

```python
if self.q1_enabled:
    self.gym.refresh_net_contact_force_tensor(self.sim)
```

### Step 6: 集成到 reward

```python
def compute_reward(self):
    self.rew_buf[:] = self.successes.float()

    if self.q1_enabled:
        q1 = self._compute_q1()
        self.extras["q1"] = q1
        self.rew_buf += q1 * self.q1_reward_scale
```

### Step 7: 启动训练

```bash
python -u train_script.py \
  ... \
  task.env.q1Enabled=True \
  task.env.q1RewardScale=1.0
```

### 移植检查清单

- [ ] yaml 中加了 q1Enabled / q1RewardScale / q1VerticalOnly
- [ ] env __init__ 读取配置
- [ ] Q1_CONTACT_BODY_NAMES 定义
- [ ] _init_q1_contact_and_surfaces 调用
- [ ] post_physics_step 刷新接触力
- [ ] compute_reward 中加 Q1
- [ ] 测试：训练能正常启动，extras["q1"] 有值
- [ ] 测试：不加 q1Enabled 时 reward = success 不变


## 3. 核心函数详解

### 3.1 `_init_q1_contact_and_surfaces` — 初始化

```python
def _init_q1_contact_and_surfaces(self):
    # 1. 获取接触力 tensor（Isaac Gym 的 net contact force）
    _cf = self.gym.acquire_net_contact_force_tensor(self.sim)
    self.q1_cf_tensor = gymtorch.wrap_tensor(_cf).view(self.num_envs, -1, 3)
    # shape: [num_envs, num_bodies, 3]
    # 每个 body 的 [Fx, Fy, Fz] 合力

    # 2. 查找手部刚体在 rigid_body_states 中的 local index
    self.q1_contact_body_indices = torch.tensor(
        [self._robot_body_dict[name] for name in self.Q1_CONTACT_BODY_NAMES],
        dtype=torch.long, device=self.device
    )
    # 3. 加载物体表面点云
    self._init_q1_object_surfaces()
```

**移植要点：**
- `_robot_body_dict` 在 robot asset 加载时创建：`self.gym.get_asset_rigid_body_dict(robot_asset)`
- 如果你的 env 没有存这个 dict，需要在 robot 加载时存一下
- `acquire_net_contact_force_tensor` 只需调一次（获取 GPU tensor 指针），之后用 `refresh` 更新数据

### 3.2 `_init_q1_object_surfaces` — 物体表面点云

```python
def _init_q1_object_surfaces(self):
    # 分配每个 env 的点云缓冲区
    self._q1_env_obj_pts = torch.zeros(
        (self.num_envs, self._num_q1_obj_points, 3), device=self.device
    )
    self._q1_env_obj_norms = torch.zeros(
        (self.num_envs, self._num_q1_obj_points, 3), device=self.device
    )

    # 遍历所有物体，加载或缓存表面点云
    for i, fn in enumerate(self.object_fns):
        if fn not in self._q1_obj_surf_pts:
            mesh_path = self._q1_find_mesh_path(fn)
            if mesh_path is not None:
                pts, nms = self._q1_load_mesh_surface(mesh_path, 256)
            else:
                # fallback: 球面随机点
                pts = torch.randn(256, 3) / pts.norm(dim=-1) * 0.05
                nms = pts / pts.norm(dim=-1)
            self._q1_obj_surf_pts[fn] = (pts, nms)

    # 设置每个 env 的点云（不同 env 可能分到不同物体）
    for i in range(self.num_envs):
        fn = self.object_fns[i % len(self.object_fns)]
        pts, nms = self._q1_obj_surf_pts[fn]
        self._q1_env_obj_pts[i] = pts
        self._q1_env_obj_norms[i] = nms
```

**为什么需要物体表面点云：** Q1 需要知道"手指用力的方向相对于物体表面是什么"。物体的表面法向量告诉我们哪个方向的力是"指向物体内部"的。


### 3.3 `_q1_load_mesh_surface` — OBJ/STL 解析 + 面积加权采样

```python
def _q1_load_mesh_surface(mesh_path, num_points=256, device='cuda'):
    # 1. 解析 mesh 文件（OBJ 或 STL），提取顶点和面
    #    OBJ: 读 "v" 行（顶点）和 "f" 行（面索引）
    #    STL: 读二进制头的三角面数，跳过属性后读 50 字节/面

    # 2. 计算每个三角面的面积（0.5 * |cross(v1-v0, v2-v0)|）

    # 3. 面积加权随机采样 num_points 个表面点
    #    面积越大的面被采样的概率越高
    #    用重心坐标(barycentric)在面内随机插值

    # 4. 对每个采样点，面法向量 = cross / |cross|（归一化）

    return sampled_points [num_points, 3], normals [num_points, 3]
```

**移植要点：** 这是纯 Python + numpy/torch 的 mesh 处理，不依赖 Isaac Gym。可以复制粘贴。


### 3.4 `_compute_q1` — 核心算法（约 80 行）

```python
def _compute_q1(self, env_ids=None):
    # ====== 获取输入数据 ======
    # body_pos:     [N, 22, 3]   22个手部刚体的世界坐标
    # obj_pos:      [N, 3]       物体世界坐标
    # obj_quat:     [N, 4]       物体旋转四元数
    # env_pts:      [N, 256, 3]  物体表面采样点（物体本地坐标）
    # env_nms:      [N, 256, 3]  物体表面法向量（物体本地坐标）
    # cf:           [N, 22, 3]   22个手部刚体的接触力

    # ====== 步骤1: 将物体表面点变换到世界坐标 ======
    rot_mat = quat_to_matrix(obj_quat)              # [N, 3, 3]
    world_pts = obj_pos.unsqueeze(1) + (env_pts @ rot_mat.T)  # [N, 256, 3]
    world_norms = env_nms @ rot_mat.T                # [N, 256, 3]

    # ====== 步骤2: 判断哪些手部刚体与物体接触 ======
    contact_state = (|contact_force| > 0.03)         # [N, 22] bool
    # 阈值 0.03N 的接触力才视为"有效接触"

    # ====== 步骤3: 为每个手部刚体找最近的物体表面点 ======
    dist = cdist(body_pos, world_pts)                # [N, 22, 256]
    nearest_idx = dist.argmin(dim=-1)                # [N, 22]

    # ====== 步骤4: 法向对齐滤波 ======
    # 接触力方向应与物体表面法向量对齐（指向物体内部）
    surface_dir = (near_pts - obj_pos) / |near_pts - obj_pos|
    align = surface_dir · surface_norm               # [N, 22]
    contact_state *= (align > 0.2)  # → 余弦相似度 > 0.2 才保留

    # ====== 步骤5: 方向力 ======
    # 力方向 = 表面法向的反方向（表面法向指向外部，力指向内部）
    forces = -surface_norm * contact_state           # [N, 22, 3]

    # ====== 步骤6: 力矩 = r × F ======
    r = near_pts - obj_pos                           # [N, 22, 3]
    torques = cross(r, forces)                       # [N, 22, 3]

    # ====== 步骤7: wrench 矩阵 = [F, τ] = [N, 22, 6] ======
    wrench = cat([forces, torques], dim=-1)

    # ====== 步骤8: 抓取矩阵 G = W^T W → 特征值 → isotropy ======
    G = wrench^T @ wrench                            # [N, 6, 6]
    eigvals = eigvalsh(G)                            # [N, 6] 从小到大
    isotropy = eigvals_min / eigvals_max             # [N]

    # ====== 步骤9: 三个辅助指标 ======
    contact_frac = mean(contact_state, dim=-1)       # [N] 接触比例
    wrench_energy = mean(|wrench|, dim=-1)            # [N] 力-力矩能量
    antipodal = mean(force_angles > 134°, dim=-1)    # [N] 对跖度

    # ====== 步骤10: 加权组合 ======
    Q1 = 0.4*isotropy + 0.15*contact_frac + 0.1*energy + 0.35*antipodal
    # 不成功的 env → Q1=0（没有接触力）
```

**Q1 四个子指标的意义：**

| 子指标 | 权重 | 含义 | 好的抓取 |
|--------|------|------|---------|
| **isotropy** | 0.4 | grasp matrix 条件数 | 6 个 wrench 方向力均衡 |
| **antipodal** | 0.35 | 力方向对跖度 | 相对的指头用力相反 |
| **contact_frac** | 0.15 | 有效接触数/22 | 手完全包覆物体 |
| **wrench_energy** | 0.1 | 力-力矩平均能量 | 手指用了足够的力 |

### 3.5 辅助函数列表

| 函数 | 作用 |
|------|------|
| `_q1_find_mesh_path(urdf_fn)` | 根据 URDF 路径找对应 mesh 文件 (.stl/.obj) |
| `_q1_load_mesh_surface(path, n)` | 面积加权采样 n 个表面点 + 法向量 |
| `_q1_quat_to_rot_matrix(wxyz)` | 四元数 [w,x,y,z] → 3x3 旋转矩阵 |
| `_compute_q1(env_ids)` | **核心算法**（见 §3.4） |


## 4. 奖励集成

### 4.1 训练时

```
reward = success + Q1 × q1RewardScale
```

- `success` = 0 或 1（物体被举起且手指/手掌接近物体）
- `Q1` = 0~0.15（近似），仅 success=1 时有值
- `q1RewardScale` = 1.0~10.0（推荐 1.0）

**Q1 只在成功抓取时提供梯度信号**（失败时接触力几乎为零 → Q1≈0）。这避免了"失败但 Q1 高"的噪声。

### 4.2 在 PPO 中

PPO 的 `rews` 直接用 `env.rew_buf`（已包含 success + Q1），无需修改 PPO 代码。

```python
# residual_ppo.py 第403行
rews = r.to(self.device)  # r 来自 env.step()，已含 Q1
```

### 4.3 Q1 训练曲线

tensorboard 输出 `Episode/q1` 标签，可监控 Q1 走势：
```
Episode/q1: step=1801, value=0.076  (初始)
Episode/q1: step=4000, value=0.097  (训练后 +27%)
```


## 5. 使用方式

### 5.1 开启 Q1 训练

```bash
CUDA_VISIBLE_DEVICES=2 python -u train_script.py \
  ... \
  task.env.q1Enabled=True \
  task.env.q1RewardScale=1.0
```

### 5.2 纯 Q1 训练（不包含 collision）

```bash
task.env.q1Enabled=True task.env.collisionEnabled=False
```

### 5.3 Q1 + Collision 联合训练

```bash
task.env.q1Enabled=True \
task.env.collisionEnabled=True \
task.env.collisionRewardScale=1.0
```

### 5.4 查看训练效果

```bash
# 在 tensorboard 中查看
tensorboard --logdir runs_ppo/your_run/

# 关键指标：
# Train/mean_reward     → 应 > success_rate (多了 Q1 部分)
# Episode/q1            → 应逐渐上升
# Train/current_success_rate → 应不下降
```


## 6. 性能考量

### 6.1 计算开销

Q1 每步运行一次 `_compute_q1()`（在 `compute_reward` 中）：
- 矩阵运算：`torch.bmm`, `torch.cdist`, `torch.linalg.eigvalsh`
- 数据量：N envs × 22 contacts × 256 surface points
- 不会显著影响训练速度（相比 forward + backward + simulate）

### 6.2 GPU 内存

```
_q1_env_obj_pts:   num_envs × 256 × 3 × 4 bytes
q1_cf_tensor:      num_envs × num_bodies × 3 × 4 bytes
```

以 7000 envs 为例：约 21 MB，可忽略不计。

### 6.3 初次加载

初始化时需为每个独特的物体加载 mesh 文件并采样 256 个点。物体数量越多，启动越慢（但只需加载一次）。


## 7. 调参建议

| 参数 | 推荐 | 说明 |
|------|------|------|
| `q1RewardScale` | 1.0~3.0 | 过大 → policy 可能忽略 success 优化；过小 → Q1 梯度过弱 |
| `_num_q1_obj_points` | 256 | 物体表面采样点数。更多 → 更精确但更慢 |
| contact 阈值 | 0.03 N | 0.03N 以上的接触力才计入"有效接触" |
| align 阈值 | 0.2 | 余弦相似度 > 0.2 的力-法线对齐才保留（cos(78°)≈0.2） |
| antipodal 阈值 | -0.7 | 力方向夹角 arccos(-0.7) ≈ 134° 以上视为对跖 |

子指标权重一般不需要调整。如果要改，确保总和 ≈ 1.0。


## 8. 开发过程中踩过的坑

### 8.1 接触力 tensor 的 index 是 rigid body index，不是 actor index
`q1_cf_tensor` 按 rigid body 排列（所有 env 的所有 body），不是按 actor。需要通过 `_robot_body_dict` 查找 hand body 的 local index。

### 8.2 contact state 比 raw force 更稳定
直接用 `|force|` 会导致噪声大。用 `|force| > 0.03` 二值化后再计算更稳健。

### 8.3 obect surface points 要在世界坐标系中计算
物体表面点在本地坐标系存储，需要 `quat_to_matrix(obj_rot)` 旋转到世界坐标，再加上 `obj_pos`。

### 8.4 Q1 只在成功 env 中有效
失败的 env 手离物体远，接触力 ≈ 0，Q1 也 ≈ 0。reward = success + Q1×scale 中 success=0 时 Q1 也几乎为 0，自然形成门控。

### 8.5 曲面的表面法线方向需检查
从 STL/OBJ 文件中计算的三角形面法线指向哪一边？如果（align > 0.2）条件过滤掉了错误的力方向，说明法线方向正确。

### 8.6 q1RewardScale 不要太大
`q1RewardScale=10` 时 Q1×10 ≈ 1.0，和 success=1.0 同等量级，可能导致 policy 过度优化 Q1 而忽略 success。


## 9. 最小移植示例

```python
# ====== env __init__ ======
self.q1_enabled = cfg.get("q1Enabled", False)
self.q1_reward_scale = cfg.get("q1RewardScale", 1.0)

# ====== env 初始化完成后 ======
if self.q1_enabled:
    # 1. 接触力 tensor
    _cf = self.gym.acquire_net_contact_force_tensor(self.sim)
    self.q1_cf_tensor = gymtorch.wrap_tensor(_cf).view(self.num_envs, -1, 3)
    # 2. 手部刚体索引
    body_dict = self.gym.get_asset_rigid_body_dict(robot_asset)
    self.q1_ci = torch.tensor([body_dict[n] for n in HAND_BODY_NAMES], device=self.device)
    # 3. 物体表面点云（load_mesh_surface 需自行实现）
    self.q1_pts = torch.zeros(num_envs, 256, 3, device=self.device)
    self.q1_nms = torch.zeros(num_envs, 256, 3, device=self.device)
    for i, fn in enumerate(self.object_fns):
        pts, nms = load_mesh_surface(mesh_path_for(fn), 256)
        for j in range(num_envs):
            if self.object_indices_map[j] == i:
                self.q1_pts[j], self.q1_nms[j] = pts, nms

# ====== post_physics_step ======
if self.q1_enabled:
    self.gym.refresh_net_contact_force_tensor(self.sim)

# ====== compute_reward ======
self.rew_buf[:] = self.successes.float()
if self.q1_enabled:
    q1 = self._compute_q1()
    self.extras["q1"] = q1
    self.rew_buf += q1 * self.q1_reward_scale

# ====== _compute_q1 核心（精简版） ======
def _compute_q1(self):
    # 世界坐标中的表面点
    R = quat_to_matrix(self.object_rot)
    pts = self.object_pos.unsqueeze(1) + torch.bmm(self.q1_pts, R.transpose(1,2))
    nms = torch.bmm(self.q1_nms, R.transpose(1,2))

    # 接触力 + 接触状态
    cf = self.q1_cf_tensor[:, self.q1_ci, :]
    contact = (cf.norm(dim=-1) > 0.03).float()  # [N, 22]

    # 最近物体表面点
    body_p = self.rigid_body_states[:, self.q1_ci, :3]
    near = torch.zeros_like(contact)
    # ... cdist + argmin + align filter ...
    # (约 40 行)

    # Wrench + isotropy
    F = -nms.gather(1, near_idx) * contact.unsqueeze(-1)
    tau = torch.cross(body_p - self.object_pos.unsqueeze(1), F)
    W = torch.cat([F, tau], dim=-1)  # [N, 22, 6]
    G = torch.bmm(W.transpose(1,2), W)
    eig = torch.linalg.eigvalsh(G)
    isotropy = eig[:,0] / eig[:,-1].clamp(1e-6)  # [N]
    isotropy *= (contact.sum(dim=-1) > 0).float()

    return isotropy  # 简化版 Q1
```
