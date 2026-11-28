import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from LONGTERMcassie_stand_env import CassieStandEnv

# --- point these at your best checkpoint from the standing run ---
PREV_MODEL = "cassie_stand_ppo_2026-11-27_12-27-12.zip"
PREV_VECNORM = "vec_normalize_2026-11-27_12-27-12.pkl"

TOTAL_TIMESTEPS = 5_000_000  # expect to need several million; bump as needed
RAMP_FRACTION = 0.5          # difficulty goes 0 -> 1 over the first half of training


class DifficultyCurriculum(BaseCallback):
    """Linearly ramps env difficulty (reset randomness + push strength) from
    0 to 1 over the first RAMP_FRACTION of training. Starting soft avoids
    throwing full-strength shoves at a policy that's never seen any, which
    would just blow up the gradient early on."""

    def __init__(self, total_timesteps, ramp_fraction=0.5, verbose=0):
        super().__init__(verbose)
        self.ramp_steps = max(1, int(total_timesteps * ramp_fraction))

    def _on_step(self):
        difficulty = min(1.0, self.num_timesteps / self.ramp_steps)
        self.training_env.set_attr("difficulty", difficulty)
        return True


if __name__ == "__main__":
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    models_dir = f"models_{timestamp}"
    os.makedirs(models_dir, exist_ok=True)

    vec_env = make_vec_env(
        lambda: CassieStandEnv(enable_pushes=True, difficulty=0.0),
        n_envs=8,
        vec_env_cls=SubprocVecEnv,
    )
    vec_env = VecNormalize.load(PREV_VECNORM, vec_env)
    vec_env.training = True
    vec_env.norm_reward = True

    model = PPO.load(PREV_MODEL, env=vec_env, device="cpu")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=DifficultyCurriculum(TOTAL_TIMESTEPS, RAMP_FRACTION),
        reset_num_timesteps=False,
    )

    model.save(f"cassie_robust_ppo_{timestamp}")
    vec_env.save(f"vec_normalize_robust_{timestamp}.pkl")
    print("Fine-tuning complete!")
    vec_env.close()