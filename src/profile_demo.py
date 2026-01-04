import argparse

from isaaclab.app import AppLauncher

# 1. Launch App
parser = argparse.ArgumentParser(description="Isaac Lab Profiling Demo")
parser.add_argument("--mode", type=str, choices=["bad", "good"], default="bad")
parser.add_argument("--num_envs", type=int, default=4096)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. Imports
import os

import gymnasium as gym
import torch
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.direct.cartpole.cartpole_env import (
    CartpoleEnv,
    CartpoleEnvCfg,
    compute_rewards,
)
from rsl_rl.runners import OnPolicyRunner


class ProfilingCartpoleEnv(CartpoleEnv):
    def _get_rewards(self) -> torch.Tensor:
        # 1. Determine Mode from Config
        mode = self.cfg.profiling_mode  # Accessed from our custom config below

        # 2. Start NVTX Marker (Visible in Nsight Systems)
        #    Label will be "Bad Reward Calc" or "Good Reward Calc"
        torch.cuda.nvtx.range_push(f"{mode.capitalize()} Reward Calc")

        if mode == "bad":
            # BAD MODE: CPU SEQUENTIAL
            # Move data to CPU
            pole_pos = self.joint_pos[:, self._pole_dof_idx[0]].detach().cpu().numpy()
            pole_vel = self.joint_vel[:, self._pole_dof_idx[0]].detach().cpu().numpy()
            cart_vel = self.joint_vel[:, self._cart_dof_idx[0]].detach().cpu().numpy()
            reset_terminated = self.reset_terminated.detach().cpu().numpy()

            rewards = []

            # Slow Python Loop
            for i in range(self.num_envs):
                rew_alive = self.cfg.rew_scale_alive * (
                    1.0 - float(reset_terminated[i])
                )
                rew_termination = self.cfg.rew_scale_terminated * float(
                    reset_terminated[i]
                )
                rew_pole_pos = self.cfg.rew_scale_pole_pos * (pole_pos[i] ** 2)
                rew_cart_vel = self.cfg.rew_scale_cart_vel * abs(cart_vel[i])
                rew_pole_vel = self.cfg.rew_scale_pole_vel * abs(pole_vel[i])

                total = (
                    rew_alive
                    + rew_termination
                    + rew_pole_pos
                    + rew_cart_vel
                    + rew_pole_vel
                )
                rewards.append(total)

            res = torch.tensor(rewards, device=self.device)

        else:
            # GOOD MODE: GPU VECTORIZED
            # Call the JIT function directly
            res = compute_rewards(
                self.cfg.rew_scale_alive,
                self.cfg.rew_scale_terminated,
                self.cfg.rew_scale_pole_pos,
                self.cfg.rew_scale_cart_vel,
                self.cfg.rew_scale_pole_vel,
                self.joint_pos[:, self._pole_dof_idx[0]],
                self.joint_vel[:, self._pole_dof_idx[0]],
                self.joint_pos[:, self._cart_dof_idx[0]],
                self.joint_vel[:, self._cart_dof_idx[0]],
                self.reset_terminated,
            )

        # 3. Stop NVTX Marker
        torch.cuda.nvtx.range_pop()
        return res


@configclass
class ProfilingEnvCfg(CartpoleEnvCfg):
    # Override to use our custom class
    class_type = ProfilingCartpoleEnv

    # New field to store the mode ("good" or "bad")
    profiling_mode = "bad"


gym.register(
    id="Isaac-Profiling-Demo-v0",
    entry_point="__main__:ProfilingCartpoleEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": ProfilingEnvCfg},
)


def main():
    print(f"[INFO] Mode: {args_cli.mode.upper()} | Envs: {args_cli.num_envs}")

    # 1. Setup Config
    env_cfg = ProfilingEnvCfg()
    env_cfg.scene = InteractiveSceneCfg(
        num_envs=args_cli.num_envs, env_spacing=4.0, replicate_physics=True
    )
    env_cfg.profiling_mode = args_cli.mode  # Inject CLI arg into config

    # 2. Create & Wrap Env
    env = gym.make("Isaac-Profiling-Demo-v0", cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    # 3. PPO Config
    ppo_config = {
        "seed": 42,
        "device": env.unwrapped.device,
        "num_steps_per_env": 48,
        "max_iterations": 25,
        "save_interval": 50,
        "experiment_name": "profiling_demo",
        "run_name": f"{args_cli.mode}_run",
        "empirical_normalization": False,
        "obs_groups": {"policy": ["policy"]},
        "policy": {
            "class_name": "ActorCritic",
            "actor_hidden_dims": [32],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "num_learning_epochs": 4,
            "num_mini_batches": 1,  # Faster training phase
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }

    # 4. Run
    log_dir = os.path.join(os.getcwd(), "logs", "training")
    runner = OnPolicyRunner(env, ppo_config, log_dir=log_dir)
    runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
