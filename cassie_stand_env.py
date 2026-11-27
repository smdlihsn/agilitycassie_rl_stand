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

        # --- Per-actuator joint addressing ---
        # Each <motor> here drives exactly one hinge joint through a scalar
        # gear. Pulling the joint's own qpos/qvel address off the actuator's
        # transmission target (rather than assuming slice offsets, and rather
        # than reading actuator_length/actuator_velocity) is what fixes the
        # unit bug described below.
        joint_ids = self.model.actuator_trnid[:, 0]
        self.act_qpos_adr = self.model.jnt_qposadr[joint_ids].copy()
        self.act_dof_adr = self.model.jnt_dofadr[joint_ids].copy()
        self.gear = self.model.actuator_gear[:, 0].copy()
        self.joint_range = self.model.jnt_range[joint_ids].copy()  # radians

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

        # Default standing joint angles, in ACTUAL joint radians (not
        # actuator_length, which is gear-scaled -- see note in step()).
        self.default_joint_pos = self.data.qpos[self.act_qpos_adr].copy()
        # Default standing pelvis height, read from the model's own home
        # keyframe instead of a hand-picked number, so the reward target
        # matches the pose the PD controller is actually holding.
        self.default_height = float(self.data.qpos[2])
        self.last_action = np.zeros(num_actions, dtype=np.float32)

        # Per-joint PD gains, ordered to match the actuator list in the XML:
        # [hip-roll, hip-yaw, hip-pitch, knee, foot] x2 (left, right).
        # These are joint-torque-space gains (the commonly used Cassie
        # low-level-controller values) -- a reasonable starting point, not
        # guaranteed optimal for this exact model/task, so retune if needed.
        self.kp = np.array([100, 100, 88, 96, 50] * 2, dtype=np.float32)
        self.kd = np.array([10.0, 10.0, 8.0, 9.6, 5.0] * 2, dtype=np.float32)

        # Max commanded delta from the nominal pose, as a fraction of each
        # joint's own range of motion, so narrow-range joints (hip-roll/yaw,
        # foot) aren't asked to move an unrealistically large distance for a
        # given action magnitude the way a flat +/-0.25 rad offset would.
        self.action_scale = 0.3 * 0.5 * (self.joint_range[:, 1] - self.joint_range[:, 0])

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

        # Target joint angles, in actual radians (not gear-scaled units).
        target_q = self.default_joint_pos + self.action_scale * action

        ctrl_low = self.model.actuator_ctrlrange[:, 0]
        ctrl_high = self.model.actuator_ctrlrange[:, 1]

        for _ in range(self.frame_skip):
            q = self.data.qpos[self.act_qpos_adr]
            qd = self.data.qvel[self.act_dof_adr]

            # PD controller computed in JOINT-TORQUE space, then converted to
            # a motor ctrl command via each actuator's gear ratio.
            #
            # BUG FIX: the previous version ran PD directly on
            # data.actuator_length / data.actuator_velocity and wrote the
            # result straight into ctrl. For a <motor> actuator with a
            # "gear" transmission, actuator_length = gear * qpos and the
            # resulting joint torque = gear * ctrl -- so a single shared
            # kp/kd produced an *effective* stiffness that scaled with
            # gear^2, and the required ctrl scaled with gear too. With gear
            # ranging from 16 (knee/hip-pitch) to 50 (foot), a joint angle
            # error that was fine for the knee was enough to saturate the
            # foot actuator's ctrlrange (+/-0.9) almost immediately,
            # turning its PD loop into bang-bang control. That's consistent
            # with the robot standing well for ~80 steps and then falling
            # at a fairly fixed point.
            joint_torque = self.kp * (target_q - q) + self.kd * (-qd)
            ctrl = joint_torque / self.gear

            self.data.ctrl[:] = np.clip(ctrl, ctrl_low, ctrl_high)
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        # Pelvis state
        pelvis_height = self.data.qpos[2]
        qw, qx, qy, qz = self.data.qpos[3:7]
        upright = 1.0 - 2.0 * (qx**2 + qy**2)

        # Reward shaping
        alive_bonus = 1.0
        # height_reward now targets the model's own home-keyframe pelvis
        # height (~1.006 for this XML) instead of a hardcoded 0.92, which
        # was asking the policy to hold a crouch below the pose the PD
        # target and keyframe were built around.
        height_reward = np.exp(-15.0 * (pelvis_height - self.default_height) ** 2)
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
