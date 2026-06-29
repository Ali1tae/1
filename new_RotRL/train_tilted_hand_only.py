"""Train Shadow Hand grasping across one or more tilted-world angles."""

import json
import os
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import gym
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

from isaacgym import gymapi  # noqa: F401
import isaacgymenvs
from isaacgymenvs.tasks import isaacgym_task_map
from isaacgymenvs.utils.utils import set_np_formatting, set_seed

import tasks  # noqa: F401
from new_RotRL.tilted_hand_only_grasp import TiltedHandOnlyGrasp


TASK_NAME = "tilted_hand_only_grasp"


def configure_tilted_training(cfg):
    with open_dict(cfg):
        cfg.task.name = TASK_NAME
        cfg.task_name = TASK_NAME

        cfg.task.env.armController = "qpos"
        cfg.task.env.trackingReferenceFile = "tasks/grasp_ref_shadow.pkl"
        cfg.task.env.trackingReferenceLiftTimestep = 11
        cfg.task.env.randomizeTrackingReference = True
        cfg.task.env.randomizeGraspPose = True
        cfg.task.env.resetDofPosRandomInterval = 0

        cfg.task.env.numActions = 24
        cfg.hand.numActions = 24
        cfg.hand.num_obs_dict.lastact = 24
        include_world_tilt = bool(cfg.get("tilt_include_observation", True))
        if include_world_tilt:
            cfg.hand.num_obs_dict.worldtilt = 3

        cfg.task.env.worldTiltAngles = cfg.get(
            "tilt_angles", [0.0, 15.0, 30.0, 45.0]
        )
        cfg.task.env.worldTiltAxis = cfg.get(
            "tilt_axis", [0.0, 1.0, 0.0]
        )
        cfg.task.env.worldTiltSampling = cfg.get(
            "tilt_sampling", "random"
        )
        cfg.task.env.worldTiltLogInterval = cfg.get(
            "tilt_log_interval", 100
        )
        cfg.task.env.worldTiltPointCloudFrame = cfg.get(
            "tilt_pointcloud_frame", "table"
        )

        # The original hand-only checkpoint was trained with 40-step episodes.
        # Keep that baseline unless a dedicated tilted-task override is given.
        cfg.task.env.episodeLength = cfg.get("tilt_episode_length", 40)

        # Gravity is shared by the complete sim, so one rollout can contain
        # only one angle. Collect one rollout per angle before every PPO update
        # to avoid optimizing consecutive updates on different tasks.
        balanced_updates = bool(cfg.get("tilt_balanced_updates", True))
        if balanced_updates and len(cfg.task.env.worldTiltAngles) > 1:
            cfg.task.env.worldTiltSampling = "cycle"
            cfg.train.params.nsteps = len(cfg.task.env.worldTiltAngles)
            cfg.train.params.sampler = "random"

        # Every angle, including 0 degrees, must use the same physical scene.
        # TiltedHandOnlyGrasp builds its own rotatable table geometry.
        cfg.task.env.render.enable = False
        cfg.task.env.render.appearance_realistic = False

        if (
            include_world_tilt
            and "worldtilt" not in cfg.task.env.observationType.split("+")
        ):
            cfg.task.env.observationType += "+worldtilt"
        elif (
            not include_world_tilt
            and "worldtilt" in cfg.task.env.observationType.split("+")
        ):
            cfg.task.env.observationType = "+".join(
                part
                for part in cfg.task.env.observationType.split("+")
                if part != "worldtilt"
            )

        # Assign after all hand-specific changes because OmegaConf materializes
        # this interpolation as a separate task configuration.
        cfg.task.hand_config = cfg.hand


def build_runner(cfg, env):
    train_param = cfg.train.params
    is_testing = cfg.test

    if not is_testing:
        run_name = cfg.get(
            "run_name",
            f"{TASK_NAME}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}",
        )
        log_dir = os.path.join(train_param.log_dir, run_name)
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "config.json"), "w") as file:
            json.dump(OmegaConf.to_container(cfg), file, indent=4)
    else:
        log_dir = None

    if train_param.name != "ppo_onestep":
        raise ValueError("Tilted hand-only training supports PPOOneStep only")

    from algo import ppo_onestep
    from new_RotRL.tilted_ppo import TiltedPPO

    runner = TiltedPPO(
        vec_env=env,
        actor_critic_class=ppo_onestep.ActorCritic,
        train_param=train_param,
        log_dir=log_dir,
        apply_reset=False,
        action_dim=env.num_active_hand_dofs,
    )

    if cfg.checkpoint:
        if is_testing:
            runner.load_pretrained(cfg.checkpoint, is_testing=True)
        elif cfg.get("resume", False):
            runner.load_resume(cfg.checkpoint)
        else:
            runner.load_pretrained(
                cfg.checkpoint,
                action_std=cfg.get("pretrained_action_std", 0.15),
            )
            runner.configure_pretrained_finetuning(
                learning_rate=cfg.get(
                    "pretrained_learning_rate", 3e-5
                ),
                epochs=cfg.get("pretrained_epochs", 2),
                freeze_backbone=cfg.get(
                    "pretrained_freeze_backbone", True
                ),
            )
            eval_rounds = int(cfg.get("pretrained_eval_rounds", 1))
            if eval_rounds > 0:
                runner.evaluate_pretrained(eval_rounds)
    return runner


@hydra.main(version_base="1.3", config_path="../tasks", config_name="config")
def main(cfg: DictConfig):
    set_np_formatting()
    configure_tilted_training(cfg)
    print(
        "Tilt training schedule: "
        f"angles={list(cfg.task.env.worldTiltAngles)}, "
        f"sampling={cfg.task.env.worldTiltSampling}, "
        f"rollouts_per_update={cfg.train.params.nsteps}, "
        f"sampler={cfg.train.params.get('sampler', 'sequential')}"
    )
    isaacgym_task_map[TASK_NAME] = TiltedHandOnlyGrasp

    rank = int(os.getenv("RANK", "0"))
    cfg.seed = set_seed(
        cfg.seed,
        torch_deterministic=cfg.torch_deterministic,
        rank=rank,
    )

    env = isaacgymenvs.make(
        cfg.seed,
        cfg.task_name,
        cfg.task.env.numEnvs,
        cfg.sim_device,
        cfg.rl_device,
        cfg.graphics_device_id,
        cfg.headless,
        cfg.multi_gpu,
        cfg.capture_video,
        cfg.force_render,
        cfg,
    )
    if cfg.capture_video:
        env.is_vector_env = True
        env = gym.wrappers.RecordVideo(
            env,
            f"videos/{TASK_NAME}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}",
            step_trigger=lambda step: step % cfg.capture_video_freq == 0,
            video_length=cfg.capture_video_len,
        )

    runner = build_runner(cfg, env)
    runner.run()


if __name__ == "__main__":
    main()
