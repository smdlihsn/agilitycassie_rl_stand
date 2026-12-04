import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer


class CassieStandEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        xml_path="/home/hasanu/cassie_rl/agilitycassie/scene.xml",
        render_mode=None,
        enable_pushes=True,
        reset_difficulty=1.0,
        push_difficulty=1.0,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.viewer = None

        # enable_pushes: whether step() ever injects a scripted shove.
        # reset_difficulty: 0..1, scales how far off-balance episodes start
        #   (joint noise, pelvis tilt, partial crouch).
        # push_difficulty: 0..1, scales how strong mid-episode pushes get.
        # Kept independent (rather than one combined "difficulty") so a
        # curriculum/eval setup can control exposure to each separately --
        # otherwise reward during a hard-reset moment and reward during a
        # hard-push moment get blended into one signal that's difficult to
        # attribute to either behavior.
        # A callback typically raises these over training (see
        # finetune_robust.py). Set enable_pushes=False when you want to
        # manually drag the robot in the viewer yourself, so a scripted
        # push doesn't fight your mouse perturbation on the same body.
        self.enable_pushes = enable_pushes
        self.reset_difficulty = float(np.clip(reset_difficulty, 0.0, 1.0))
        self.push_difficulty = float(np.clip(push_difficulty, 0.0, 1.0))

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.frame_skip = 40
        self.max_steps = 1000
        self.step_count = 0

        num_actions = self.model.nu
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(num_actions,), dtype=np.float32
        )

        obs_dim = (self.model.nq - 2) + self.model.nv + num_actions
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # --- Per-actuator joint addressing ---
        joint_ids = self.model.actuator_trnid[:, 0]
        self.act_qpos_adr = self.model.jnt_qposadr[joint_ids].copy()
        self.act_dof_adr = self.model.jnt_dofadr[joint_ids].copy()
        self.gear = self.model.actuator_gear[:, 0].copy()
        self.joint_range = self.model.jnt_range[joint_ids].copy()  # radians

        self.pelvis_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "cassie-pelvis"
        )

        self.home_key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "home"
        )
        mujoco.mj_resetData(self.model, self.data)
        if self.home_key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        else:
            self.data.qpos[2] = 0.95
        mujoco.mj_forward(self.model, self.data)

        self.default_joint_pos = self.data.qpos[self.act_qpos_adr].copy()
        self.default_height = float(self.data.qpos[2])
        self.last_action = np.zeros(num_actions, dtype=np.float32)

        # Per-joint PD gains: [hip-roll, hip-yaw, hip-pitch, knee, foot] x2
        self.kp = np.array([100, 100, 88, 96, 50] * 2, dtype=np.float32)
        self.kd = np.array([10.0, 10.0, 8.0, 9.6, 5.0] * 2, dtype=np.float32)
        # Widened from 0.3 -> 0.6 of each joint's half-range: the old value
        # was enough to resist a light nudge by stiffening up, but far too
        # small to express an actual recovery move (wide stance, deep knee
        # bend, planting a foot out). Joints are already range-limited by
        # the model itself, so an oversized target just saturates against
        # that limit rather than causing instability.
        self.action_scale = 0.6 * 0.5 * (self.joint_range[:, 1] - self.joint_range[:, 0])

        # --- Push-recovery state ---
        self.current_push_force = np.zeros(3, dtype=np.float64)
        self.push_steps_remaining = 0
        self.push_timer = 0  # steps (at 50Hz) until the next scripted push

    def set_reset_difficulty(self, difficulty):
        self.reset_difficulty = float(np.clip(difficulty, 0.0, 1.0))

    def set_push_difficulty(self, difficulty):
        self.push_difficulty = float(np.clip(difficulty, 0.0, 1.0))

    def _get_obs(self):
        qpos = self.data.qpos[2:].copy()
        qvel = np.clip(self.data.qvel.copy(), -10.0, 10.0)
        return np.concatenate([qpos, qvel, self.last_action]).astype(np.float32)

    def _schedule_next_push(self):
        # Next push arrives in roughly 2-6 sim-seconds (100-300 steps @ 50Hz)
        self.push_timer = int(self.np_random.integers(100, 300))

    def _trigger_push(self):
        d = self.push_difficulty
        # Light touch most of the time, occasionally a harder shove, scaled
        # by difficulty so early fine-tuning isn't getting knocked flat.
        max_force = 15.0 + d * 135.0  # ~15N (light) up to ~150N (hard) at d=1
        mag = self.np_random.uniform(0.25 * max_force, max_force)
        direction = self.np_random.normal(size=3)
        direction[2] *= 0.25  # mostly horizontal, slight vertical component
        direction /= np.linalg.norm(direction) + 1e-8
        self.current_push_force = mag * direction
        self.push_steps_remaining = int(self.np_random.integers(3, 12))  # ~0.06-0.24s

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.last_action = np.zeros(self.model.nu, dtype=np.float32)
        self.current_push_force[:] = 0.0
        self.push_steps_remaining = 0
        self._schedule_next_push()

        mujoco.mj_resetData(self.model, self.data)
        if self.home_key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        else:
            self.data.qpos[2] = 0.95

        d = self.reset_difficulty

        # Joint-angle and velocity noise, scaled by difficulty: 0.02 rad base
        # (what it originally trained on) up to ~0.2 rad at full difficulty.
        joint_noise = 0.02 + d * 0.18
        vel_noise = 0.05 + d * 0.45
        self.data.qpos[7:] += self.np_random.uniform(
            -joint_noise, joint_noise, size=self.model.nq - 7
        )
        self.data.qvel[:] += self.np_random.uniform(
            -vel_noise, vel_noise, size=self.model.nv
        )

        # Random pelvis tilt, up to ~15 degrees at full difficulty, so it
        # doesn't only ever start from a perfectly upright pose.
        tilt_deg = d * 15.0
        if tilt_deg > 0:
            axis = self.np_random.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-8
            angle = np.radians(self.np_random.uniform(-tilt_deg, tilt_deg))
            half = angle / 2.0
            tilt_quat = np.array(
                [np.cos(half), *(np.sin(half) * axis)], dtype=np.float64
            )
            base_quat = self.data.qpos[3:7].copy()
            new_quat = np.zeros(4)
            mujoco.mju_mulQuat(new_quat, tilt_quat, base_quat)
            self.data.qpos[3:7] = new_quat

        # Occasionally start a bit lower (partial crouch), scaled by difficulty
        crouch = self.np_random.uniform(0.0, 0.12 * d)
        self.data.qpos[2] -= crouch

        mujoco.mj_forward(self.model, self.data)

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0)

        target_q = self.default_joint_pos + self.action_scale * action

        ctrl_low = self.model.actuator_ctrlrange[:, 0]
        ctrl_high = self.model.actuator_ctrlrange[:, 1]

        if self.enable_pushes:
            if self.push_steps_remaining > 0:
                self.push_steps_remaining -= 1
                if self.push_steps_remaining == 0:
                    self.current_push_force[:] = 0.0
            else:
                self.push_timer -= 1
                if self.push_timer <= 0:
                    self._trigger_push()

        for _ in range(self.frame_skip):
            q = self.data.qpos[self.act_qpos_adr]
            qd = self.data.qvel[self.act_dof_adr]

            joint_torque = self.kp * (target_q - q) + self.kd * (-qd)
            ctrl = joint_torque / self.gear

            self.data.ctrl[:] = np.clip(ctrl, ctrl_low, ctrl_high)

            if self.enable_pushes and self.pelvis_id >= 0:
                self.data.xfrc_applied[self.pelvis_id, :3] = self.current_push_force

            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        pelvis_height = self.data.qpos[2]
        qw, qx, qy, qz = self.data.qpos[3:7]
        upright = 1.0 - 2.0 * (qx**2 + qy**2)

        alive_bonus = 1.0
        height_reward = np.exp(-15.0 * (pelvis_height - self.default_height) ** 2)
        upright_reward = np.exp(-8.0 * (1.0 - upright) ** 2)
        smooth_penalty = 0.05 * np.sum(np.square(action - self.last_action))
        drift_penalty = 0.1 * np.sum(np.square(self.data.qpos[:2]))

        reward = float(
            alive_bonus + height_reward + upright_reward - smooth_penalty - drift_penalty
        )
        self.last_action = action.copy()

        terminated = bool(pelvis_height < 0.60 or upright < 0.6)
        truncated = bool(self.step_count >= self.max_steps)

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, {}

    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        if self.viewer.is_running():
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
