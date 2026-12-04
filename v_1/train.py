from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from v_1.oldcassie_stand_env import CassieStandEnv
import os
import time

timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
models_dir = f"models_{timestamp}"
os.makedirs(models_dir, exist_ok=True)

if __name__ == "__main__":
    vec_env = make_vec_env(CassieStandEnv, n_envs=8, vec_env_cls=SubprocVecEnv)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,  # bumped from 0.001 -- policy/value had converged (explained_variance 0.999)
                        # while ep_len_mean plateaued at ~80 steps, so give it more exploration
        device="cpu",
    )

    model.learn(total_timesteps=5_000_000)

    # Save both the policy weights AND the observation normalization stats
    model.save(f"cassie_stand_ppo_{timestamp}")
    vec_env.save(f"vec_normalize_{timestamp}.pkl")
    print("Training complete!")
    vec_env.close()