import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from v_1.oldcassie_stand_env import CassieStandEnv

raw_env = DummyVecEnv([lambda: CassieStandEnv(render_mode="human")])
env = VecNormalize.load("vec_normalize_2026-11-27_12-27-12.pkl", raw_env)
env.training = False
env.norm_reward = False

model = PPO.load("cassie_stand_ppo_2026-11-27_12-27-12.zip", device="cpu")

obs = env.reset()
while True:
    step_start = time.time()

    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)

    elapsed = time.time() - step_start
    if elapsed < 0.02:
        time.sleep(0.02 - elapsed)