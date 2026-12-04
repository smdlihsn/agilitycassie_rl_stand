import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer


class CassieStandEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, xml_path="/home/hasanu/cassie_rl/agilitycassie/scene.xml", render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.viewer = None

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # 50 Hz policy rate (2000 Hz physics / 40 substeps)
        self.frame_skip = 40
        self.max_steps = 1000
        self.step_count = 0

        # 10 actuated motors
        num_actions = self.model.nu
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(num_actions,), dtype=np.float32
        )

        # Observation: height + orientation + joint pos + joint vel + previous action
        obs_dim = (self.model.nq - 2) + self.model.nv + num_actions
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Load 'home' keyframe to capture default standing joint angles
        self.home_key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "home"
        )
        mujoco.mj_resetData(self.model, self.data)
        if self.home_key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        else:
            self.data.qpos[2] = 0.95
        mujoco.mj_forward(self.model, self.data)

        # Save default motor positions (actuator_length gives each motor's current angle)
        self.default_motor_pos = self.data.actuator_length.copy()
        self.last_action = np.zeros(num_actions, dtype=np.float32)

        # PD gains (stiff enough to hold weight, compliant enough for spring legs)
        self.kp = 120.0
        self.kd = 6.0

    def _get_obs(self):
        qpos = self.data.qpos[2:].copy()
        qvel = np.clip(self.data.qvel.copy(), -10.0, 10.0)
        return np.concatenate([qpos, qvel, self.last_action]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.last_action = np.zeros(self.model.nu, dtype=np.float32)

        mujoco.mj_resetData(self.model, self.data)
        if self.home_key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        else:
            self.data.qpos[2] = 0.95

        # Small perturbation so policy learns active recovery
        self.data.qpos[7:] += self.np_random.uniform(-0.02, 0.02, size=self.model.nq - 7)
        self.data.qvel[:] += self.np_random.uniform(-0.05, 0.05, size=self.model.nv)
        mujoco.mj_forward(self.model, self.data)

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1
        action = np.clip(action, -1.0, 1.0)

        # Target motor angles = standing pose + small learned offset (+/- 0.25 rad)
        target_pos = self.default_motor_pos + 0.25 * action

        ctrl_low = self.model.actuator_ctrlrange[:, 0]
        ctrl_high = self.model.actuator_ctrlrange[:, 1]

        # Run 2000 Hz PD loop inside the 40 physics substeps
        for _ in range(self.frame_skip):
            pos_error = target_pos - self.data.actuator_length
            vel_error = -self.data.actuator_velocity
            torque = self.kp * pos_error + self.kd * vel_error
            self.data.ctrl[:] = np.clip(torque, ctrl_low, ctrl_high)
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        # Pelvis state
        pelvis_height = self.data.qpos[2]
        qw, qx, qy, qz = self.data.qpos[3:7]
        upright = 1.0 - 2.0 * (qx**2 + qy**2)

        # Reward shaping
        alive_bonus = 1.0
        height_reward = np.exp(-15.0 * (pelvis_height - 0.92) ** 2)
        upright_reward = np.exp(-8.0 * (1.0 - upright) ** 2)
        # Penalize jittery action changes and drifting away from center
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