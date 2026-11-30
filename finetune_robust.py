import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize, sync_envs_normalization
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from MOREFINETUNINGcassie_stand_env import CassieStandEnv

# --- point these at your current push-robust checkpoint ---
PREV_MODEL = "cassie_robust_ppo_2026-11-27_14-27-22.zip"
PREV_VECNORM = "vec_normalize_robust_2026-11-27_14-27-22.pkl"

N_ENVS = 8
TOTAL_TIMESTEPS = 20_000_000  # overnight-scale; adjust to the time you actually have
RAMP_FRACTION = 0.6           # difficulty ramps over the first 60% of this run

# Where this run currently stands (from your last test), used as the ramp's
# starting point rather than jumping straight back to max difficulty.
START_RESET_DIFF, END_RESET_DIFF = 0.3, 1.0
START_PUSH_DIFF, END_PUSH_DIFF = 0.1, 1.0

# Fixed, representative conditions for evaluation -- NOT ramped, so "best
# model" comparisons are apples-to-apples across the whole run instead of
# being confounded by a moving curriculum.
EVAL_RESET_DIFF = 0.5
EVAL_PUSH_DIFF = 1.0

# The action_scale widening changes what the policy's existing outputs
# *mean* (same numbers now move the joints further), so a lower LR for this
# run smooths the relearning instead of letting a sudden mapping change
# cause a big, disruptive update on day one.
FINETUNE_LR = 1e-4

# Periodic safety-net checkpoint, spaced coarsely -- this is "resume after
# a crash" insurance, not a fine-grained log. Separate from the eval-driven
# "best" checkpoint below, which saves adaptively whenever performance
# actually improves rather than on a fixed schedule.
CHECKPOINT_EVERY_STEPS = 500_000
EVAL_EVERY_STEPS = 100_000
N_EVAL_EPISODES = 10


class DifficultyCurriculum(BaseCallback):
    """Linearly ramps reset_difficulty and push_difficulty independently
    from their start values to 1.0 over the first RAMP_FRACTION of training."""

    def __init__(self, total_timesteps, ramp_fraction, verbose=0):
        super().__init__(verbose)
        self.ramp_steps = max(1, int(total_timesteps * ramp_fraction))

    def _on_step(self):
        t = min(1.0, self.num_timesteps / self.ramp_steps)
        reset_diff = START_RESET_DIFF + t * (END_RESET_DIFF - START_RESET_DIFF)
        push_diff = START_PUSH_DIFF + t * (END_PUSH_DIFF - START_PUSH_DIFF)
        self.training_env.set_attr("reset_difficulty", reset_diff)
        self.training_env.set_attr("push_difficulty", push_diff)
        return True


class EvalCallbackWithVecNormalize(EvalCallback):
    """Standard EvalCallback, plus: whenever it finds a new best, also save
    the current VecNormalize stats next to it. Without this, resuming
    fine-tuning from best_model.zip later would pair it with stale/mismatched
    normalization stats."""

    def _on_step(self):
        prev_best = self.best_mean_reward
        result = super()._on_step()
        if self.best_mean_reward > prev_best and self.best_model_save_path is not None:
            vec_norm_env = self.model.get_vec_normalize_env()
            if vec_norm_env is not None:
                vec_norm_env.save(
                    os.path.join(self.best_model_save_path, "best_vecnormalize.pkl")
                )
        return result


if __name__ == "__main__":
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    models_dir = f"models_{timestamp}"
    os.makedirs(models_dir, exist_ok=True)

    vec_env = make_vec_env(
        lambda: CassieStandEnv(
            enable_pushes=True,
            reset_difficulty=START_RESET_DIFF,
            push_difficulty=START_PUSH_DIFF,
        ),
        n_envs=N_ENVS,
        vec_env_cls=SubprocVecEnv,
    )
    vec_env = VecNormalize.load(PREV_VECNORM, vec_env)
    vec_env.training = True
    vec_env.norm_reward = True

    eval_raw_env = DummyVecEnv(
        [
            lambda: CassieStandEnv(
                enable_pushes=True,
                reset_difficulty=EVAL_RESET_DIFF,
                push_difficulty=EVAL_PUSH_DIFF,
            )
        ]
    )
    eval_env = VecNormalize.load(PREV_VECNORM, eval_raw_env)
    eval_env.training = False
    eval_env.norm_reward = False

    model = PPO.load(PREV_MODEL, env=vec_env, device="cpu")
    # Override the learning rate from the loaded checkpoint (see FINETUNE_LR
    # note above). _setup_lr_schedule() is the SB3-internal call needed to
    # make the new value actually take effect after a load.
    model.learning_rate = FINETUNE_LR
    model._setup_lr_schedule()

    checkpoint_callback = CheckpointCallback(
        save_freq=max(CHECKPOINT_EVERY_STEPS // N_ENVS, 1),
        save_path=models_dir,
        name_prefix="cassie_ckpt",
        save_vecnormalize=True,
    )
    difficulty_callback = DifficultyCurriculum(TOTAL_TIMESTEPS, RAMP_FRACTION)
    eval_callback = EvalCallbackWithVecNormalize(
        eval_env,
        best_model_save_path=models_dir,
        log_path=models_dir,
        eval_freq=max(EVAL_EVERY_STEPS // N_ENVS, 1),
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=CallbackList([checkpoint_callback, difficulty_callback, eval_callback]),
        reset_num_timesteps=False,
    )

    model.save(os.path.join(models_dir, f"cassie_robust_final_{timestamp}"))
    vec_env.save(os.path.join(models_dir, f"vec_normalize_final_{timestamp}.pkl"))
    print("Fine-tuning complete!")
    vec_env.close()
    eval_env.close()
