# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

DemoGrasp 是一个通用灵巧抓取框架（ICLR 2026），通过单步 PPO 强化学习 + 单条人类演示来学习抓取策略。支持 7 种机器人手 embodiment（Inspire、Shadow、FR3+Shadow、UR5+Allegro、UR5+SVH、FR3+二指夹爪、FR3+DClaw 夹爪），使用 PointNet 骨干网络处理点云观测。

论文: [arXiv](https://arxiv.org/abs/2509.22149) | [OpenReview](https://openreview.net/forum?id=Bf4FeuW0Mr)

## 环境依赖

- **IsaacGym Preview 4**（NVIDIA 专有库）和 **IsaacGymEnvs** 必须预先安装
- Python 3.8.19, PyTorch 2.3.0+cu121，其余依赖（numpy, sapien, hydra 等）按 README 用 pip 安装
- 从 [Google Drive](https://drive.google.com/drive/folders/1NXDcMI5IXalOwauryWvXCz3h2n2IzBQ6?usp=sharing) 下载 assets 和 checkpoints，解压到 `assets/` 和 `ckpt/`

## 运行命令

所有功能通过 `python run_rl_grasp.py` + Hydra 参数覆盖 运行。Hydra 配置根文件为 `tasks/config.yaml`，默认加载 `tasks/task/grasp.yaml`、`tasks/train/PPOOneStep.yaml`、`tasks/hand/fr3_inspire_tac.yaml`。

### 评估已训练策略

```bash
python run_rl_grasp.py task=grasp train=PPOOneStep test=True num_envs=175 \
    task.env.observationType="eefpose+objinitpose+objpcl" \
    task.env.armController=pose \
    task.env.asset.multiObjectList="union_ycb_unidex/union_ycb_debugset.yaml" \
    task.env.randomizeTrackingReference=True \
    task.env.randomizeGraspPose=True \
    task.env.trackingReferenceFile=tasks/grasp_ref_inspire.pkl \
    task.env.episodeLength=50 \
    task.env.enablePointCloud=True \
    train.params.is_vision=True \
    checkpoint='ckpt/inspire.pt'
```

7 种手各自评估脚本见 `play_policy.sh`。无头机器加 `headless=True`。物体集切换：`union_ycb_unidex/union_ycb_debugset.yaml`（调试）、`test_set_seen_cat.yaml`（见过类别）、`test_set_unseen_cat.yaml`（未见类别）。

### 训练

```bash
python -u run_rl_grasp.py task=grasp train=PPOOneStep hand=fr3_inspire_tac \
    num_envs=7000 task.env.armController=pose \
    task.env.trackingReferenceFile=tasks/grasp_ref_inspire.pkl \
    task.env.trackingReferenceLiftTimestep=13 \
    task.env.asset.multiObjectList="union_ycb_unidex/union_ycb_debugset.yaml" \
    task.env.randomizeTrackingReference=True task.env.randomizeGraspPose=True \
    task.env.resetDofPosRandomInterval=0.2 \
    task.env.observationType="eefpose+objinitpose+objpcl" \
    task.env.episodeLength=40 task.env.enablePointCloud=True \
    train.params.is_vision=True task.env.enableRobotTableCollision=False
```

7 种手各自训练脚本见 `train.sh`。checkpoint 和 TensorBoard 日志保存在 `runs_ppo/`。完整 DexGraspNet 基准（3200 物体）需设置 `task.env.asset.multiObjectList="union_ycb_unidex/train_set.yaml"` 和 `num_envs=6400`。策略约 2000 轮迭代后达到高成功率。

### 采集机器人数据集（LeRobot v2.0 格式）

```bash
python run_rl_grasp.py ... checkpoint='ckpt/inspire.pt' \
    +debug=collect_real_dataset num_envs=175 +num_episodes=30000
```

需要带显示器的机器，显存 ≥20GB。数据保存至 `data/datasets/$robot_name_$datetime`。

### 演示回放（不训练，仅回放参考轨迹）

```bash
python run_rl_grasp.py task=grasp num_envs=16 \
    task.env.asset.multiObjectList="union_ycb_unidex/example.yaml" +debug=test_demo_replay
```

### 关节测试

```bash
python run_rl_grasp.py task=grasp +debug=check_joint
```

## 架构

### 算法：单步 PPO

与标准 PPO（每时间步决策）不同，DemoGrasp 的策略在每回合开始时输出**单个规划**。动作由以下组成：
- **6 维接近规划**：末端执行器位置 + 姿态（axis-angle），相对于物体
- **N 个手部自由度**（可选）：手指关节目标（仅当 `randomizeGraspPose=True` 时）

随后环境执行开环跟踪+接近控制器（`generate_reaching_plan_idx()` → `compute_reference_actions()`），持续 `max_episode_length` 步。奖励为稀疏二值信号：若回合结束时物体被抬升 >0.1m 且手靠近物体 → 1.0，否则 0.0（`tasks/reward.py` 中的 `reward_binary`）。桌面碰撞会清零奖励。

### 训练迭代数据流

1. 策略（`ActorCritic.forward()`）输出动作 = `[接近规划(6), 手部自由度(N)]`
2. 环境调用 `generate_reaching_plan_idx()` 计算插值后的接近和跟踪运动规划
3. 循环 `max_episode_length` 步：`compute_reference_actions()` → `env.step()`
4. 最终步：若物体被抬升 >0.1m → success = 1
5. 转换（obs, action, reward）存入 `RolloutStorage`
6. PPO 更新：`compute_returns()` → mini-batch `evaluate()` → surrogate + value loss

### 关键文件和目录

| 路径 | 作用 |
|---|---|
| `run_rl_grasp.py` | Hydra CLI 入口。解析配置，创建环境，委托给 `build_runner()` 或调试模式 |
| `tasks/grasp.py` (~1800行) | 核心 `Grasp(VecTask)` IsaacGym 环境：场景创建、IK 求解器、观测构建、参考动作计算、物理步进 |
| `tasks/reward.py` | 二值稀疏奖励：`物体抬升 > 0.1m AND 手靠近物体 → 1.0` |
| `tasks/utils.py` | 位姿插值、点云加载、FPS 采样 |
| `tasks/config.yaml` | Hydra 根配置，设置 task/train/hand 的默认值 |
| `tasks/task/grasp.yaml` | 环境超参数（物理、相机、观测、随机化、奖励） |
| `tasks/train/PPOOneStep.yaml` | PPO 训练超参数（网络结构、学习率、clip、熵系数、epoch 数等） |
| `tasks/hand/*.yaml` | 各机器人配置（URDF 路径、自由度索引、关节限位、观测尺寸） |
| `algo/ppo_onestep/module.py` | `ActorCritic` 网络：PointNet 骨干 → MLP actor（tanh-压缩高斯策略）+ MLP critic |
| `algo/ppo_onestep/ppo.py` | `PPO` 类：rollout 收集、训练循环、日志记录、checkpoint |
| `algo/ppo_onestep/storage.py` | `RolloutStorage`：转换缓冲区、GAE 回报计算、mini-batch 生成 |
| `algo/pn_utils/` | PointNet 骨干（`pointnet.py`）、MLP 工具、以及 ManiSkill-Learn 副本（backbone/head 库） |
| `data/dataset_utils.py` | `LerobotDatasetWriter`/`LerobotDatasetReader`：LeRobot v2.0 格式读写 |
| `assets/union_ycb_unidex/train_set.yaml` | 训练物体集（DexGraspNet 基准 3200 物体） |
| `tasks/grasp_ref_*.pkl` | 各机器人的 pickle 格式演示轨迹 |
| `ckpt/*.pt` | 预训练策略 checkpoint（~16MB/个，共 7 个） |

### 配置系统

Hydra 从 `tasks/config.yaml` 组合三层配置：
```yaml
defaults:
  - task: grasp          # tasks/task/grasp.yaml
  - train: #${task}PPO   # tasks/train/PPOOneStep.yaml
  - hand: fr3_inspire_tac # tasks/hand/fr3_inspire_tac.yaml
```

所有 Hydra 覆盖使用点号表示法（如 `task.env.armController=pose`、`train.params.is_vision=True`）。调试模式使用 `+debug=` 前缀（因为 `debug` 在配置 schema 中未声明）。

### ActorCritic 网络细节

- **PointNet 骨干**：3 维输入（xyz），输出 `pc_emb_dim` 维特征（默认 128）。通过 `maniskill_learn` 的 `getPointNet()` 注册。
- **Actor**：MLP [256,256,256] + SELU 激活 → `act_dim` 维输出（对角高斯的均值）
- **Critic**：独立 MLP [256,256,256] → 标量价值
- **Log-std**：可学习对角参数，初始化为 `log(init_noise_std)`
- **动作压缩**：对高斯采样结果施加 `tanh`（通过 `tanh_squash_and_log_prob` 做变量替换修正）
- PointNet + MLP 联合训练：观测在 `pc_start_idx` 处拆分——点云区域经 PointNet 处理，embedding 与状态观测拼接后送入 actor/critic

### 观测类型

由 `task.env.observationType`（加号分隔的 token）控制：
- `eefpose`：末端执行器位置 + 姿态
- `objinitpose`：物体初始位置
- `objpcl`：物体点云（经 PointNet 骨干处理）
- `armdof`：手臂关节位置（默认训练中未使用）

当 `enablePointCloud=True` 且 `is_vision=True` 时，PointNet 骨干被激活。

### 机器人手 embodiment

| 配置键 | 手 | 手臂自由度 | 手部自由度 | 参考文件 |
|---|---|---|---|---|
| `fr3_inspire_tac` | Inspire 触觉手 | 7 (FR3) | 12 | `grasp_ref_inspire.pkl` |
| `shadow_simple` | Shadow 手（浮空基座） | 6 | 18 | `grasp_ref_shadow.pkl` |
| `fr3_shadow` | Shadow 手 + FR3 | 7 | 18 | `grasp_ref_shadow.pkl` |
| `ur5_allegro` | Allegro 手 + UR5 | 6 | 16 | `grasp_ref_allegro.pkl` |
| `ur5_svh` | Schunk SVH + UR5 | 6 | 9 | `grasp_ref_svh.pkl` |
| `fr3_panda_gripper` | Panda 二指夹爪 + FR3 | 7 | 1（夹爪宽度） | `grasp_ref_panda_gripper.pkl` |
| `fr3_dclaw_gripper` | DClaw 三指夹爪 + FR3 | 7 | 3（夹爪自由度） | `grasp_ref_dclaw_gripper.pkl` |

### 跟踪参考文件（.pkl）

用 `pickle` 序列化的预录制演示轨迹，定义：
- `wrist_position` / `wrist_quat`：末端执行器轨迹
- `grasp_pose`：抓取时手部关节配置
- `lift_timestep`：从接近阶段切换到抬升阶段的时间步

训练时 `randomizeTrackingReference=True` 会向这些轨迹添加噪声以增强鲁棒性。

### LeRobot 数据集格式

数据集采集（`+debug=collect_real_dataset`）使用 `LerobotDatasetWriter`，写入：
- 每回合一个 parquet 文件，含观测、动作和元数据
- `meta/` 目录含数据集信息（fps、相机配置、机器人名称）
- 可配置相机视角（`task.env.render.camera_ids`）和随机化

## 注意事项

- 本项目**没有 setup.py、requirements.txt、Makefile 或 CI/CD**。依赖通过 pip 手动安装。
- IsaacGym Preview 4 是 NVIDIA 专有软件，需单独安装。
- `tasks/__init__.py` 将 `Grasp` 环境类注册到 `isaacgymenvs` 的 task map，使 `isaacgymenvs.make()` 能实例化它。
- TensorBoard 日志保存在 `runs_ppo/`，格式为 `grasp_YYYY-MM-DD_HH-MM-SS/`。
- 代码使用 `torch.jit` 风格的设备放置——大多数张量位于 `vec_env.device`（GPU）上。