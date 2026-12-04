Agility Cassie robot model from the repo: https://github.com/google-deepmind/mujoco_menagerie/tree/main/agility_cassie. The robot is simulated in Mujoco. Used gymnasium for the env.

Trained with PPO using stable_baselines3 and then finetuned. the v2 works, almost no resistance to the puses. v3 is resistant since I introduced reset_diffiulty and push_difficulty.
However, v3 is jittery and generally less stable. V3's best models somehow work good on v2's env. 

Work in progress.
