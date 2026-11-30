import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from MOREFINETUNINGcassie_stand_env import CassieStandEnv

# enable_pushes=False so your own Ctrl+drag perturbations in the viewer
# aren't competing with a scripted push on the same body.
raw_env = DummyVecEnv(
    [
        lambda: CassieStandEnv(
            render_mode="human",
            enable_pushes=False,
            reset_difficulty=0.0,
            push_difficulty=0.0,
        )
    ]
)
env = VecNormalize.load("models_2026-11-28_22-46-24/cassie_ckpt_vecnormalize_18027008_steps.pkl", raw_env)
env.training = False
env.norm_reward = False

model = PPO.load("models_2026-11-28_22-46-24/cassie_ckpt_18027008_steps.zip", device="cpu")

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
