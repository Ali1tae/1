from isaacgymenvs.tasks import isaacgym_task_map
from .grasp_6test import Grasp

isaacgym_task_map["grasp"] = Grasp

from .storage_6test import RolloutStorage
from .module_6test import ActorCritic
from .ppo_6test import PPO
