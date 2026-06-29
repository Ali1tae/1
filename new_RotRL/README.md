# Tilted World：倾斜物体环境验证

## 目的

本实验不再修改手的参考轨迹，也不旋转手腕朝向。

验证方式改为同时旋转：

- 桌面
- 物体初始姿态
- 重力方向

手仍执行 `play_hand_only.py` 使用的原始 top-down 轨迹。这样可以观察同一套
手部运动面对不同物体朝向时的抓取表现。

所有实现均位于 `new_RotRL/rotate_play.py`，不修改原任务环境。

## 坐标关系

设世界倾斜旋转为 `R`，原始桌面法向为：

```text
n0 = [0, 0, 1]
```

倾斜后的桌面法向和重力为：

```text
n = R * n0
gravity = -9.81 * n
```

桌面姿态和物体释放姿态都使用四元数 `R`。物体从桌面法向方向上方释放：

```text
release_pos = table_center + n * (table_half_thickness + drop_height)
```

因此物体会沿垂直桌面的方向自由下落，而不是沿世界坐标 `-Z` 下落。

## 手轨迹

以下参考数据保持不变：

- `wrist_initobj_pos`
- `wrist_quat`
- `hand_qpos`

物体沉降两秒后，脚本读取物体完整的 `XYZ` 中心，然后才初始化手并构建
reaching plan：

```text
hand_target = settled_object_center + original_wrist_offset
```

固定基座 Shadow Hand 的平移关节相对 hand actor 原点，因此代码内部还会减去
该 actor 的环境内原点，避免多环境位置重复偏移。

每次 episode 重置也遵循相同顺序：

1. 手移动到高处停放位置
2. 物体恢复到倾斜后的释放姿态
3. 等待物体自由下落并稳定
4. 读取物体完整 `XYZ` 中心
5. 初始化手并执行 reaching plan

## 多角度

PhysX 重力是 sim 级参数，同一个 sim 中不能让不同 env 使用不同重力方向。

因此：

```bash
--world_tilt 0 30 60
```

会依次启动三个独立 sim，而不是在一个 sim 中创建三组角度。可视化模式下，
关闭当前 viewer 后才会启动下一个角度。

Headless 多角度运行必须指定有限回合数：

```bash
python new_RotRL/rotate_play.py --headless --episodes 3 \
    --world_tilt 0 30 60
```

## 参数

| 参数 | 含义 |
|---|---|
| `--world_tilt` | 桌面、物体和重力的倾斜角度，可传多个值 |
| `--rot_axis X Y Z` | 世界坐标中的倾斜轴，默认 Y 轴 |
| `--num_envs` | 每个独立 sim 的环境数量 |
| `--episodes` | 每个 sim 运行的回合数，`0` 表示持续运行 |
| `--grasp_hold_steps` | 抓紧后、抬升前额外保持的轨迹步数 |

## 运行

```bash
# 原始水平桌面基线
python new_RotRL/rotate_play.py --hand shadow_simple --num_envs 16 \
    --world_tilt 0 --rot_axis 0 1 0

# 绕世界 Y 轴倾斜 30 度
python new_RotRL/rotate_play.py --hand shadow_simple --num_envs 16 \
    --world_tilt 30 --rot_axis 0 1 0

# 依次可视化 0、30、60 度；关闭 viewer 后进入下一组
python new_RotRL/rotate_play.py --hand shadow_simple --num_envs 16 \
    --world_tilt 0 30 60 --rot_axis 0 1 0

# Headless 自动运行并依次统计
python new_RotRL/rotate_play.py --headless --episodes 3 \
    --hand shadow_simple --num_envs 16 \
    --world_tilt 0 30 60 --rot_axis 0 1 0
```

## 结果解释

成功判定不再固定使用世界 `Z` 位移，而是检测物体沿桌面法向离开初始稳定
位置的距离。这避免倾斜后仅因坐标系变化而漏判。

需要注意：虽然重力始终垂直桌面，复杂物体旋转后接触表面会发生变化。
物体可能以不同姿态稳定，这正是该实验希望引入的物体朝向变化。

## 倾斜抓取训练

训练代码同样完全隔离在 `new_RotRL`：

```text
new_RotRL/
├── tilted_hand_only_grasp.py
├── train_tilted_hand_only.py
└── train_tilted.sh
```

它继承 `newRL/HandOnlyGrasp`：策略仍然只输出 18 个 Shadow Hand 关节调整，
六个手腕虚拟关节执行原始参考轨迹。

### 多角度约束

Isaac Gym 的重力是 sim 级参数，因此同一个 sim 中的不同 env 不能同时使用
不同重力方向。训练采用以下方式：

1. PPO 每次 rollout 开始时重置全部 env
2. 从角度列表中随机选择一个角度
3. 使用 `gym.set_sim_params` 原地修改重力
4. 同步旋转全部 env 的桌面和物体释放姿态
5. 物体稳定后执行该 rollout
6. 下一次 rollout 再采样角度

整个训练过程只创建一次 sim，不会为每个角度反复销毁和创建 sim。

### 混合训练

```bash
CUDA_VISIBLE_DEVICES=1 python -u new_RotRL/train_tilted_hand_only.py \
  train=PPOOneStep hand=shadow_simple num_envs=7000 headless=True \
  '+tilt_angles=[0,15,30,45]' \
  '+tilt_axis=[0,1,0]' \
  '+tilt_sampling=random' \
  task.env.asset.multiObjectList="union_ycb_unidex/union_ycb_debugset.yaml" \
  task.env.observationType="eefpose+objinitpose+objpcl" \
  task.env.enablePointCloud=True \
  train.params.is_vision=True
```

`random` 表示每个 rollout 从离散角度列表中均匀随机采样。使用
`'+tilt_sampling=cycle'` 可以按 `0 → 15 → 30 → 45` 循环，适合调试和公平
覆盖。只传一个角度就是固定角训练：

```bash
'+tilt_angles=[30]'
```

环境自动在普通状态与点云之间添加 `worldtilt`，即桌面法向三维向量。物体
点云仍由实际稳定后的物体姿态变换到世界坐标，并保持在 observation 末尾。

奖励会把物体、手掌和指尖变换回桌面局部坐标，再复用原始 binary reward：

- 成功提升方向是桌面法向
- 桌面碰撞判定垂直于桌面
- 手腕参考轨迹不旋转

### 验证模型

建议分别固定每个角度进行测试：

```bash
CUDA_VISIBLE_DEVICES=1 python -u new_RotRL/train_tilted_hand_only.py \
  train=PPOOneStep hand=shadow_simple num_envs=64 \
  test=True headless=False \
  checkpoint=runs_ppo/tilted_hand_only_grasp_xxx/model_xxx.pt \
  '+tilt_angles=[30]' '+tilt_sampling=cycle' \
  task.env.asset.multiObjectList="union_ycb_unidex/example.yaml" \
  task.env.observationType="eefpose+objinitpose+objpcl" \
  task.env.enablePointCloud=True \
  train.params.is_vision=True
```

模型仍保存在：

```text
runs_ppo/<run_name>/model_<iteration>.pt
```

### 预训练与断点续训

这里区分两个场景。

使用旧的 0 度 `newRL` 权重作为初始化：

```bash
CUDA_VISIBLE_DEVICES=1 python -u new_RotRL/train_tilted_hand_only.py \
  train=PPOOneStep hand=shadow_simple num_envs=7000 headless=True \
  checkpoint=runs_ppo/hand_only_grasp_xxx/model_3200.pt \
  '+resume=False' \
  '+tilt_angles=[0,15,30,45]' \
  task.env.asset.multiObjectList="union_ycb_unidex/union_ycb_debugset.yaml" \
  task.env.observationType="eefpose+objinitpose+objpcl" \
  task.env.enablePointCloud=True \
  train.params.is_vision=True
```

旧模型没有 `worldtilt` 三维输入。加载器会保持 PointNet 和其余网络参数，
将 actor/critic 第一层扩展三列，并把新增倾角列权重初始化为 0。训练 iteration
和优化器从头开始，但策略初始行为尽量保持旧 0 度模型。

继续新的倾斜训练 checkpoint：

```bash
CUDA_VISIBLE_DEVICES=1 python -u new_RotRL/train_tilted_hand_only.py \
  train=PPOOneStep hand=shadow_simple num_envs=7000 headless=True \
  checkpoint=runs_ppo/tilted_hand_only_grasp_xxx/model_3200.pt \
  '+resume=True' \
  '+tilt_angles=[0,15,30,45]' \
  task.env.asset.multiObjectList="union_ycb_unidex/union_ycb_debugset.yaml" \
  task.env.observationType="eefpose+objinitpose+objpcl" \
  task.env.enablePointCloud=True \
  train.params.is_vision=True \
  train.params.max_iterations=20000
```

`resume=True` 会恢复：

- 模型参数
- Adam 优化器状态
- 下一次 iteration
- 自适应学习率
- 累计 timestep 和训练时间

`max_iterations` 是训练结束时的总 iteration，而不是额外训练量。例如从
3201 继续到 20000，应设置 `train.params.max_iterations=20000`。

旧版仅含模型权重的 checkpoint 不能使用 `resume=True`，只能作为预训练权重。

### PPO 状态坐标

输入 PPO 的倾斜场景状态包括：

- `objinitpose`：物体自由下落稳定后的世界坐标位置和四元数，已经包含桌面
  倾斜以及物体自身随机旋转
- `objpcl`：使用当前稳定物体位姿变换到世界坐标后的点云
- `worldtilt`：桌面法向三维向量
- `eefpose`：手腕的世界坐标位姿

`worldtilt` 位于普通状态和 `objpcl` 之间。PointNet 仍只读取 observation
最后 `512*3` 维，因此不会把倾角误当成点云。

### 计算开销

当前实现不会重建 sim，角度切换只调用一次 `set_sim_params` 并批量写入 actor
root state，开销相对物理 rollout 很小。

主要开销仍是原始 `Grasp.reset_idx` 每次让物体自由下落约两秒。它保证每个
随机位置和物体姿态都经过真实接触稳定。后续若确认初始化分布足够稳定，可做
第二阶段优化：

- 将沉降时间从 2 秒缩短到 0.5-1 秒
- 为“角度、物体类型、初始姿态”离线缓存稳定状态
- 训练时直接恢复缓存状态，并保留少量在线自由下落样本

第一版没有启用缓存，优先保证与 `rotate_play.py` 的物理初始化一致。
