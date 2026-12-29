"""Train the docking policy with PPO, on the CPU.

Run:  python train.py
"""
import argparse
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from docking_env import DockingEnv


class Progress(BaseCallback):
    """Start with easy positions, make them harder, and print how it is going."""

    def __init__(self, total, lines=20):
        super().__init__()
        self.total, self.lines, self.printed = total, lines, 0

    def _on_training_start(self):
        self.started = time.time()
        print("  progress   difficulty   success rate   average reward   time")

    def _on_rollout_start(self):
        difficulty = min(1.0, 0.3 + 1.4 * self.num_timesteps / self.total)
        self.training_env.env_method("set_difficulty", difficulty)
        done = self.num_timesteps / self.total
        if done * self.lines >= self.printed + 1 and self.model.ep_success_buffer:
            self.printed = int(done * self.lines)
            success = 100 * np.mean(self.model.ep_success_buffer)
            reward = np.mean([e["r"] for e in self.model.ep_info_buffer])
            print(f"  {100 * done:5.0f} %      {difficulty:4.2f}         {success:5.0f} %        {reward:8.1f}"
                  f"       {(time.time() - self.started) / 60:4.1f} min", flush=True)

    def _on_step(self):
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=8, help="robots that practise at the same time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="docking_policy.zip")
    args = parser.parse_args()

    torch.set_num_threads(2)
    env = make_vec_env(DockingEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       vec_env_kwargs={"start_method": "fork"})  # shares memory between the copies
    model = PPO(
        "MlpPolicy", env, device="cpu", seed=args.seed,
        n_steps=512, batch_size=512, n_epochs=8, gamma=0.99,
        learning_rate=lambda left: 5e-4 * left + 3e-5,  # big steps first, small steps later
        policy_kwargs={"net_arch": [64, 64], "log_std_init": -0.7},
    )
    print(f"Training for {args.steps:,} steps with {args.envs} robots at the same time.")
    model.learn(total_timesteps=args.steps, callback=Progress(args.steps))
    model.save(args.out)
    env.close()
    print(f"Saved {args.out}")
