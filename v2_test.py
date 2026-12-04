import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from v2_cassie_stand_env import CassieStandEnv

# enable_pushes=False so your own Ctrl+drag perturbations in the viewer
# aren't competing with a scripted push on the same body.
raw_env = DummyVecEnv(
    [lambda: CassieStandEnv(render_mode="human", enable_pushes=False, difficulty=0.0)]
)
env = VecNormalize.load("old_models/vec_normalize_robust_2026-11-27_14-27-22.pkl", raw_env)
env.training = False
env.norm_reward = False

model = PPO.load("old_models/cassie_robust_ppo_2026-11-27_14-27-22.zip", device="cpu")

obs = env.reset()
print("Running. Ctrl+drag a body in the viewer to perturb it. Ctrl+C resets the pose.")
print("Close the viewer window (or kill this process) to quit.")

while True:
    step_start = time.time()
    try:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
    except KeyboardInterrupt:
        print("Resetting...")
        obs = env.reset()
        continue

    elapsed = time.time() - step_start
    if elapsed < 0.02:
        time.sleep(0.02 - elapsed)