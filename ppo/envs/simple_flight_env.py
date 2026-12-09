"""SimpleFlight: restricted policy observations and a 100 Hz control rate."""

from importlib.resources import files
import tomllib

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import register, registry
from gymnasium.vector.utils import batch_space
from jax import Array
from jax.scipy.spatial.transform import Rotation

from crazyflow.dynamics import Dynamics
from crazyflow.envs.drone_env import DroneEnv
from crazyflow.sim.pipeline import append_fn
from crazyflow.sim.sim import select_dynamics_fn
from crazyflow.sim.visualize import draw_line, draw_points
from crazyflow.utils import leaf_replace
from .domain_randomization import SO_RPY_ROTOR_DRAG_RANDOMIZERS


class SimpleFlightEnv(DroneEnv):
    """Sample a task per world at reset; all tasks share state and reference inputs.

    Task order is takeoff, landing, tracking, sequence. Landing means settling at
    ``landing_height`` above the floor, not contact or motor shutdown.
    Reset options may contain ``task`` (a task name) to select a task explicitly.
    Episodes use Crazyflow's next-step autoreset convention.
    """

    TASKS = ("takeoff", "landing", "tracking", "sequence")

    def __init__(
        self,
        *,
        task_probabilities: tuple[float, float, float, float] = (0.2, 0.2, 0.4, 0.2),
        takeoff_start_height: float = 0.1,
        landing_height: float = 0.1,
        hover_height_min: float = 0.8,
        hover_height_max: float = 1.3,
        position_tolerance: float = 0.15,
        speed_tolerance: float = 0.15,
        dwell_time: float = 0.5,
        tracking_success_fraction: float = 0.9,
        transition_time: float = 2.0,
        n_samples: int = 10,
        samples_dt: float = 0.1,
        trajectory_time: float = 18.0,
        trajectory_type: str = "lissajous",
        num_envs: int = 1,
        max_episode_time: float = 18.0,
        dynamics: Dynamics = Dynamics.so_rpy_rotor_drag,
        drone: str = "cf2x_L250",
        dynamics_drone: str | None = None,
        freq: int = 100,
        device: str = "cpu",
        domain_randomization: bool = False,
        max_thrust: float | None = None,
        initial_position_perturbation: float | tuple[float, float, float] | None = None,
        initial_attitude_perturbation: float | tuple[float, float, float] = 0.0,
        initial_velocity_perturbation: float | tuple[float, float, float] | None = None,
    ):
        """Initialize the shared environment and task sampling settings.

        Args:
            task_probabilities: Reset probabilities in TASKS order.
            takeoff_start_height: Initial take-off height above the floor (m).
            landing_height: Target landing-approach height above the floor (m).
            hover_height_min: Minimum sampled hover height (m).
            hover_height_max: Maximum sampled hover height (m).
            position_tolerance: Maximum position error for success (m).
            speed_tolerance: Maximum speed for settled hover success (m/s).
            dwell_time: Required consecutive time in settled hover (s).
            tracking_success_fraction: Required fraction of tracking steps within tolerance.
            transition_time: Duration of each sigmoid ascent or descent (s).
            dynamics: Dynamics backend to use.
            freq: Frequency of environment steps (Hz).
            n_samples: Number of future reference points in the observation.
            samples_dt: Time between preview points (s).
            trajectory_time: Reference table horizon, at least max_episode_time (s).
            trajectory_type: 'lissajous', constant-altitude 'figure8', or 'both'
                (equal-probability selection per episode).
            num_envs: Number of parallel worlds.
            max_episode_time: Episode time limit (s).
            drone: Physical drone model and action bounds.
            dynamics_drone: Optional fitted coefficient table for so_rpy or so_rpy_rotor_drag.
            device: JAX device.
            domain_randomization: Randomize supported dynamics parameters at reset.
            max_thrust: Optional collective thrust cap in newtons, within drone action bounds.
            initial_attitude_perturbation: Uniform physical roll/pitch/yaw offsets
                within ± radians, scalar or [roll, pitch, yaw], applied at reset.
            initial_position_perturbation: Uniform reset offsets within ± meters,
                scalar or [x, y, z]. Applies to all tasks; z is sampled above the floor.
                None preserves the legacy tracking-only ±0.1 m perturbation.
            initial_velocity_perturbation: Uniform reset velocities within ± m/s,
                scalar or [vx, vy, vz]. Applies to all tasks; zero disables.
                None preserves the legacy tracking-only ±0.5 m/s perturbation.
        """
        if freq != 100:
            raise ValueError("SimpleFlight requires freq=100 Hz")
        if trajectory_type not in ("lissajous", "figure8", "both"):
            raise ValueError("trajectory_type must be 'lissajous', 'figure8', or 'both'")
        self.trajectory_type = trajectory_type
        self.trajectory_types = np.full(num_envs, "lissajous", dtype="<U9")
        self._reference_trajectory_type = "lissajous"
        probabilities = np.asarray(task_probabilities, dtype=float)
        if (
            probabilities.shape != (len(self.TASKS),)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.isclose(probabilities.sum(), 1)
        ):
            raise ValueError(
                "task_probabilities must have four nonnegative values summing to 1"
            )
        if not 0 < takeoff_start_height < hover_height_min <= hover_height_max < 2:
            raise ValueError("Require 0 < takeoff_start_height < hover heights < 2")
        if not 0 < landing_height < hover_height_min:
            raise ValueError("landing_height must be positive and below hover heights")
        if min(position_tolerance, speed_tolerance, dwell_time) <= 0:
            raise ValueError("Tolerances and dwell_time must be positive")
        if not 0 < tracking_success_fraction <= 1:
            raise ValueError("tracking_success_fraction must be in (0, 1]")
        if n_samples < 1 or samples_dt <= 0:
            raise ValueError("n_samples and samples_dt must be positive")
        if trajectory_time < max_episode_time:
            raise ValueError("trajectory_time must cover max_episode_time")
        if domain_randomization and Dynamics(dynamics) != Dynamics.so_rpy_rotor_drag:
            raise ValueError("Domain randomization requires dynamics='so_rpy_rotor_drag'")
        if max_thrust is not None and (not np.isfinite(max_thrust) or max_thrust <= 0):
            raise ValueError("max_thrust must be finite and positive")
        self.initial_position_perturbation = None
        if initial_position_perturbation is not None:
            amount = np.asarray(initial_position_perturbation, dtype=float)
            if amount.shape not in ((), (3,)) or not np.isfinite(amount).all() or np.any(amount < 0):
                raise ValueError("initial_position_perturbation must be a finite nonnegative scalar or [x, y, z]")
            self.initial_position_perturbation = np.broadcast_to(amount, (3,)).copy()
        attitude_amount = np.asarray(initial_attitude_perturbation, dtype=float)
        if (attitude_amount.shape not in ((), (3,)) or
                not np.isfinite(attitude_amount).all() or np.any(attitude_amount < 0)):
            raise ValueError("initial_attitude_perturbation must be a finite nonnegative scalar or [roll, pitch, yaw]")
        self.initial_attitude_perturbation = np.broadcast_to(attitude_amount, (3,)).copy()
        self.initial_velocity_perturbation = None
        if initial_velocity_perturbation is not None:
            amount = np.asarray(initial_velocity_perturbation, dtype=float)
            if amount.shape not in ((), (3,)) or not np.isfinite(amount).all() or np.any(amount < 0):
                raise ValueError("initial_velocity_perturbation must be a finite nonnegative scalar or [vx, vy, vz]")
            self.initial_velocity_perturbation = np.broadcast_to(amount, (3,)).copy()
        fitted_params = None
        if dynamics_drone is not None:
            backend = Dynamics(dynamics)
            if backend not in (Dynamics.so_rpy, Dynamics.so_rpy_rotor_drag):
                raise ValueError("dynamics_drone requires dynamics='so_rpy' or 'so_rpy_rotor_drag'")
            resource = files(f"crazyflow.dynamics.{backend.value}").joinpath("params.toml")
            with resource.open("rb") as stream:
                tables = tomllib.load(stream)
            if dynamics_drone not in tables:
                raise ValueError(f"Unknown fitted dynamics drone: {dynamics_drone!r}")
            names = ("acc_coef", "cmd_f_coef", "rpy_coef", "rpy_rates_coef", "cmd_rpy_coef")
            if backend == Dynamics.so_rpy_rotor_drag:
                names += ("thrust_dyn_coef", "drag_matrix")
            fitted_params = {name: tables[dynamics_drone][name] for name in names}
        super().__init__(
            num_envs=num_envs,
            max_episode_time=max_episode_time,
            dynamics=dynamics,
            drone=drone,
            freq=freq,
            device=device,
        )
        self._state_derivative = jax.jit(select_dynamics_fn(self.sim.dynamics))
        self.max_thrust = max_thrust
        if max_thrust is not None:
            low = self.single_action_space.low.copy()
            high = self.single_action_space.high.copy()
            if max_thrust < low[3]:
                raise ValueError("max_thrust must be at least the drone's minimum collective thrust")
            high[3] = min(float(high[3]), max_thrust)
            self.single_action_space = spaces.Box(low, high, dtype=np.float32)
            self.action_space = batch_space(self.single_action_space, num_envs)
        if fitted_params is not None:
            params = self.sim.data.params
            overrides = {}
            for name, value in fitted_params.items():
                current = getattr(params, name)
                array = np.atleast_1d(value)
                if array.shape != current.shape or not np.isfinite(array).all():
                    raise ValueError(f"Invalid fitted dynamics coefficient: {name}")
                overrides[name] = jax.device_put(jnp.asarray(array, dtype=current.dtype), self.sim.device)
            params = params.replace(**overrides)
            self.sim.data = self.sim.data.replace(params=params)
            # Reset and domain randomization must use the fitted baseline too.
            self.sim.default_data = self.sim.default_data.replace(params=params)
        self.n_samples = n_samples
        self.samples_dt = samples_dt
        self.sample_offsets = np.asarray(np.arange(n_samples) * freq * samples_dt, dtype=int)
        if domain_randomization:
            for randomizer in SO_RPY_ROTOR_DRAG_RANDOMIZERS:
                append_fn(self.sim.reset_pipeline, randomizer)
            self.sim.build_reset_fn()
        horizon = max(trajectory_time, max_episode_time)
        trajectory_length = int(np.ceil(horizon * freq)) + int(self.sample_offsets.max()) + 2
        self.trajectories = {kind: self._lissajous_points(
            np.arange(trajectory_length), int(round(max_episode_time * freq)), kind
        ) for kind in ("lissajous", "figure8")}
        self.trajectory = self.trajectories["figure8" if trajectory_type == "figure8" else "lissajous"]
        spec = {
            "local_samples": spaces.Box(-np.inf, np.inf, shape=(3 * n_samples,)),
            "vel": spaces.Box(-np.inf, np.inf, shape=(3,)),
            "rotation_matrix": spaces.Box(-1.0, 1.0, shape=(9,)),
            "t": spaces.Box(0, np.iinfo(np.int32).max, shape=(1,), dtype=np.int32),
        }
        self.single_observation_space = spaces.Dict(spec)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        if dwell_time > self.max_episode_time:
            raise ValueError("dwell_time must not exceed max_episode_time")
        if transition_time <= 0 or 2 * transition_time + dwell_time >= self.max_episode_time:
            raise ValueError("sequence requires time for ascent, tracking, descent, and dwell")
        self.task_probabilities = probabilities
        self.takeoff_start_height = takeoff_start_height
        self.landing_height = landing_height
        self.hover_height_min, self.hover_height_max = hover_height_min, hover_height_max
        self.position_tolerance, self.speed_tolerance = position_tolerance, speed_tolerance
        self.dwell_steps = int(np.ceil(dwell_time * self.freq))
        self.tracking_success_fraction = tracking_success_fraction
        self.transition_steps = int(round(transition_time * self.freq))
        self.sequence_landing_step = int(round((self.max_episode_time - dwell_time) * self.freq))
        self.sequence_tracking_end = self.sequence_landing_step - self.transition_steps
        if self.transition_steps < 1 or self.sequence_tracking_end <= self.transition_steps:
            raise ValueError("transition_time leaves no tracking steps in the sequence")
        self.reference_length = int(np.ceil(self.max_episode_time * self.freq)) + int(self.sample_offsets.max()) + 2
        self.task_ids = np.zeros(self.num_envs, dtype=np.int32)
        self.goals = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.reference_tables = np.zeros((self.num_envs, self.reference_length, 3), dtype=np.float32)
        self._dwell = np.zeros(self.num_envs, dtype=int)
        self._near = np.zeros(self.num_envs, dtype=int)
        self._tracking_near = np.zeros(self.num_envs, dtype=int)
        self._tracking_steps = np.zeros(self.num_envs, dtype=int)
        self._episode_steps = np.zeros(self.num_envs, dtype=int)
        self._success = np.zeros(self.num_envs, dtype=bool)
        self._has_lifted_off = np.zeros(self.num_envs, dtype=bool)

    @property
    def steps(self) -> Array:
        """Current environment step for each world."""
        return jnp.maximum(self.sim.data.core.steps // (self.sim.freq // self.freq) - 1, 0)

    @staticmethod
    @jax.jit
    def _pitch_limit_reached(quat: Array) -> Array:
        quat = quat[:, 0, :]
        x, y, z, w = (quat[:, i] for i in range(4))
        sin_pitch = 2 * (w * y - z * x) / jnp.sum(quat * quat, axis=-1)
        return jnp.abs(sin_pitch) >= jnp.sin(jnp.deg2rad(80.0))

    @staticmethod
    def _sigmoid_progress(steps: np.ndarray, duration: int) -> np.ndarray:
        """Normalized logistic curve with exact endpoints and a final hold."""
        x = np.clip(steps / duration, 0.0, 1.0)
        sigmoid = lambda value: 1.0 / (1.0 + np.exp(-12.0 * (value - 0.5)))
        return (sigmoid(x) - sigmoid(0.0)) / (sigmoid(1.0) - sigmoid(0.0))

    @staticmethod
    def _lissajous_points(steps: np.ndarray, duration: int, kind: str = "lissajous") -> np.ndarray:
        """One cycle with zero speed at both ends and gentle 20% speed ramps."""
        u = np.clip(steps / duration, 0.0, 1.0)
        ramp = 0.2
        # Integral of the quintic smoothstep speed ramp. The middle section
        # advances at constant speed; dividing by 1-ramp reaches exactly one cycle.
        def ramp_integral(v):
            return v**6 - 3 * v**5 + 2.5 * v**4

        progress = np.where(
            u < ramp,
            ramp * ramp_integral(u / ramp),
            np.where(
                u > 1 - ramp,
                1 - ramp - ramp * ramp_integral((1 - u) / ramp),
                u - ramp / 2,
            ),
        ) / (1 - ramp)
        phase = 2 * np.pi * progress
        x, y = ((np.sin(phase), np.sin(2 * phase)) if kind == "figure8" else
                (np.sin(phase + np.pi / 2), np.sin(2 * phase + np.pi)))
        return np.stack(
            [x, y,
             np.ones_like(phase) if kind == "figure8" else
             0.5 * np.sin(3 * phase + 3 * np.pi / 2) + 1.0],
            axis=-1,
        )

    def _make_references(self, task_id: int, hover_height: float) -> np.ndarray:
        steps = np.arange(self.reference_length)
        start = np.array([0.0, 0.0, self.takeoff_start_height])
        takeoff_goal = np.array([0.0, 0.0, hover_height])
        landing_start = np.array([0.0, 0.0, hover_height])
        landing_goal = np.array([0.0, 0.0, self.landing_height])
        if task_id == 0:
            progress = self._sigmoid_progress(steps, self.transition_steps)
            return start + progress[:, None] * (takeoff_goal - start)
        if task_id == 1:
            progress = self._sigmoid_progress(steps, self.transition_steps)
            return landing_start + progress[:, None] * (landing_goal - landing_start)
        if task_id == 2:
            return self.trajectories[self._reference_trajectory_type][:self.reference_length]
        # Translate the tracking path to begin over the takeoff site and at
        # the sampled hover height. The landing starts at its last point.
        tracking_length = self.sequence_tracking_end - self.transition_steps
        path = self._lissajous_points(np.arange(tracking_length + 1), tracking_length,
                                     self._reference_trajectory_type)
        path[:, :2] -= path[0, :2]
        # Keep the sequence below the 2 m flight ceiling at all sampled heights.
        vertical_excursion = max(0.0, min(0.5, 1.9 - self.hover_height_max))
        path[:, 2] = takeoff_goal[2] + vertical_excursion * (path[:, 2] - path[0, 2])
        landing_goal[:2] = path[-1, :2]
        result = np.empty((self.reference_length, 3))
        ascent = self._sigmoid_progress(steps[:self.transition_steps], self.transition_steps)
        result[:self.transition_steps] = start + ascent[:, None] * (takeoff_goal - start)
        result[self.transition_steps:self.sequence_tracking_end] = path[:-1]
        descent = self._sigmoid_progress(
            steps[self.sequence_tracking_end:] - self.sequence_tracking_end,
            self.transition_steps,
        )
        result[self.sequence_tracking_end:] = path[-1] + descent[:, None] * (landing_goal - path[-1])
        return result

    def _reset(self, mask: Array | None = None, options: dict | None = None) -> None:
        selected = (
            np.ones(self.num_envs, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        )
        if not selected.any():
            return
        task = (options or {}).get("task")
        if task is not None and task not in self.TASKS:
            raise ValueError(f"task must be one of {self.TASKS}")
        count = int(selected.sum())
        ids = (
            self.np_random.choice(len(self.TASKS), size=count, p=self.task_probabilities)
            if task is None
            else np.full(count, self.TASKS.index(task))
        )
        self.sim.reset(mask=jnp.asarray(selected))
        self.task_ids[selected] = ids
        kinds = (self.np_random.choice(["lissajous", "figure8"], size=count)
                 if self.trajectory_type == "both" else np.full(count, self.trajectory_type))
        self.trajectory_types[selected] = kinds
        height = self.np_random.uniform(self.hover_height_min, self.hover_height_max, count)
        pos = np.column_stack((np.zeros((count, 2)), np.where((ids == 0) | (ids == 3), self.takeoff_start_height, height)))
        tracking_count = int((ids == 2).sum())
        pos[ids == 2] = np.array([
            self.trajectories[kind][0] for kind in kinds[ids == 2]
        ]).reshape(-1, 3)
        if self.initial_position_perturbation is None:
            # Preserve the original tracking-only reset noise by default.
            pos[ids == 2] += self.np_random.uniform(-0.1, 0.1, (tracking_count, 3))
        else:
            amount = self.initial_position_perturbation
            lower = np.broadcast_to(-amount, (count, 3)).copy()
            lower[:, 2] = np.maximum(lower[:, 2], -pos[:, 2])
            pos += self.np_random.uniform(lower, amount, (count, 3))
        vel = np.zeros((count, 3), dtype=np.float32)
        if self.initial_velocity_perturbation is None:
            vel[ids == 2] = self.np_random.uniform(-0.5, 0.5, (tracking_count, 3))
        else:
            amount = self.initial_velocity_perturbation
            vel[:] = self.np_random.uniform(-amount, amount, (count, 3))
        for world, task_id, hover_height, kind in zip(np.flatnonzero(selected), ids, height, kinds):
            self._reference_trajectory_type = kind
            self.reference_tables[world] = self._make_references(int(task_id), float(hover_height))
        self.goals[selected] = self.reference_tables[selected, -1]
        data = self.sim.data
        positions = data.states.pos.at[selected, 0, :].set(jnp.asarray(pos, dtype=jnp.float32))
        quaternions = data.states.quat
        if np.any(self.initial_attitude_perturbation > 0):
            from scipy.spatial.transform import Rotation as ScipyRotation
            angles = self.np_random.uniform(
                -self.initial_attitude_perturbation, self.initial_attitude_perturbation, (count, 3))
            rotation = ScipyRotation.from_quat(np.asarray(quaternions[selected, 0]))
            perturbed = (rotation * ScipyRotation.from_euler("xyz", angles)).as_quat()
            quaternions = quaternions.at[selected, 0].set(jnp.asarray(perturbed))
        self.sim.data = data.replace(
            states=leaf_replace(
                data.states,
                jnp.asarray(selected),
                pos=positions,
                quat=quaternions,
                vel=data.states.vel.at[selected, 0, :].set(jnp.asarray(vel)),
                ang_vel=jnp.zeros_like(data.states.ang_vel),
            )
        )
        for array in (
            self._dwell,
            self._near,
            self._tracking_near,
            self._tracking_steps,
            self._episode_steps,
            self._success,
            self._has_lifted_off,
        ):
            array[selected] = 0


    def references(self) -> Array:
        idx = jnp.clip(self.steps + self.sample_offsets[None, :], 0, self.reference_length - 1)
        return jnp.asarray(self.reference_tables)[jnp.arange(self.num_envs)[:, None], idx]

    def obs(self) -> dict[str, Array]:
        states = self.sim.data.states
        position, velocity = states.pos[:, 0], states.vel[:, 0]
        return {
            "local_samples": (self.references() - position[:, None]).reshape(self.num_envs, -1),
            "vel": velocity,
            # Row-major body-to-world rotation matrix.
            "rotation_matrix": Rotation.from_quat(states.quat[:, 0, :]).as_matrix().reshape(self.num_envs, 9),
            "t": jnp.asarray(self._episode_steps, dtype=jnp.int32)[:, None],
        }

    def _out_of_bounds(self, pos: Array) -> Array:
        return jnp.any(jnp.abs(pos) > jnp.array([2.0, 2.0, 2.0]), axis=-1)

    def _failures(self) -> Array:
        pos = self.sim.data.states.pos[:, 0, :]
        # Floor support is allowed during motor spin-up, until take-off has
        # cleared its starting height by 5 cm. A later floor return is a crash.
        starting_takeoff = jnp.asarray(((self.task_ids == 0) | (self.task_ids == 3)) & ~self._has_lifted_off)
        hit_floor = (pos[:, 2] < 0.0) & ~starting_takeoff
        out_of_bounds = self._out_of_bounds(pos)
        failed = hit_floor | out_of_bounds
        if Dynamics(self.sim.dynamics) == Dynamics.so_rpy_rotor_drag:
            failed |= self._pitch_limit_reached(self.sim.data.states.quat)
        return failed

    def terminated(self) -> Array:
        ends_on_success = (self.task_ids == 1) | (self.task_ids == 3)
        return self._failures() | jnp.asarray(self._success & ends_on_success)

    def reward_components(self) -> dict[str, Array]:
        """Triangular position, attitude, velocity, acceleration, and angular-rate rewards."""
        distance = jnp.linalg.norm(
            self.references()[:, 0] - self.sim.data.states.pos[:, 0], axis=-1
        )
        speed = jnp.linalg.norm(self.sim.data.states.vel[:, 0, :], axis=-1)
        acceleration = jnp.linalg.norm(self._state_derivative(self.sim.data).acc[:, 0, :], axis=-1)
        omega = jnp.linalg.norm(self.sim.data.states.ang_vel[:, 0, :], axis=-1)
        
        # Compute the distance from the identity quaternion accounting for sign invariance
        # rotation = Rotation.from_quat(self.sim.data.states.quat[:, 0, :]).as_matrix()
        # trace(R) = 1 + 2*cos(theta). Recover the sign-invariant quaternion
        # distance to identity from the rotation matrix: sqrt(2 - 2*cos(theta/2)).
        #cos_half_angle = jnp.sqrt(jnp.clip(
        #    (jnp.trace(rotation, axis1=-2, axis2=-1) + 1.0) / 4.0, 0.0, 1.0
        #))
        #attitude_distance = jnp.sqrt(jnp.maximum(0.0, 2.0 - 2.0 * cos_half_angle))

        quat = self.sim.data.states.quat[:, 0, :]

        # Compute the distance from the identity quaternion accounting for sign invariance
        attitude_distance = jnp.sqrt(
                        jnp.maximum(0.0, 2.0 - 2.0 * jnp.abs(quat[:, 3])))

        return {
            "position_reward": jnp.maximum(0.0, 1.0 - distance / 1.0),
            "attitude_reward": jnp.maximum(0.0, 1.0 - attitude_distance / 2.0),
            "velocity_reward": jnp.maximum(0.0, 1.0 - speed / 5.0),
            # Favor low linear acceleration; zero reward at or above 5 m/s².
            "acceleration_reward": jnp.maximum(0.0, 1.0 - acceleration / 5.0),
            "omega_reward": jnp.maximum(0.0, 1.0 - omega / 5.0),
            "position_distance_m": distance,
        }

    def reward(self) -> Array:
        components = self.reward_components()
        reward = (2*components["position_reward"]
                  #+ 0.15 * components["attitude_reward"]
                  + 0.1 * components["velocity_reward"]
                  + 0.15 * components["omega_reward"]
                  + 0.15 * components["acceleration_reward"]
                )
        return jnp.where(self._failures(), -600.0, reward)

    def _apply_action(self, action: Array):
        """SimpleFlight commands roll, pitch, and thrust with yaw always zero."""
        super()._apply_action(jnp.asarray(action).at[..., 2].set(0.0))

    def step(self, action: Array) -> tuple[dict[str, Array], Array, Array, Array, dict]:
        resetting = np.asarray(self._marked_for_reset).copy()
        obs, _, _, truncated, _ = super().step(action)
        valid = ~resetting
        distance = np.asarray(jnp.linalg.norm(self.references()[:, 0] - self.sim.data.states.pos[:, 0], axis=-1))
        speed = np.asarray(jnp.linalg.norm(self.sim.data.states.vel[:, 0], axis=-1))
        self._has_lifted_off |= (
            valid
            & ((self.task_ids == 0) | (self.task_ids == 3))
            & (np.asarray(self.sim.data.states.pos)[:, 0, 2] >= self.takeoff_start_height + 0.05)
        )
        failure = np.asarray(self._failures())
        near = distance <= self.position_tolerance
        # Require approximately level attitude while settling into hover.
        quat = np.asarray(self.sim.data.states.quat)[:, 0, :]
        upright = 1 - 2 * (quat[:, 0] ** 2 + quat[:, 1] ** 2) / np.sum(quat**2, axis=-1) >= np.cos(
            np.deg2rad(15)
        )
        settled = near & (speed <= self.speed_tolerance) & upright & ~failure
        steps = np.asarray(self.steps).reshape(-1)
        final_phase = ((self.task_ids < 2) & (steps >= self.transition_steps)) | (
            (self.task_ids == 3) & (steps >= self.sequence_landing_step)
        )
        self._dwell = np.where(valid & final_phase & settled, self._dwell + 1, 0)
        self._near += valid & near
        tracking_phase = (self.task_ids == 3) & (steps >= self.transition_steps) & (steps < self.sequence_tracking_end)
        self._tracking_near += valid & tracking_phase & near
        self._tracking_steps += valid & tracking_phase
        self._episode_steps += valid
        sequence_tracked = self._tracking_near / np.maximum(self._tracking_steps, 1) >= self.tracking_success_fraction
        hover_success = (self.task_ids != 2) & (self._dwell >= self.dwell_steps) & (
            (self.task_ids != 3) | sequence_tracked
        )
        track_success = (
            (self.task_ids == 2)
            & np.asarray(truncated)
            & (self._near / np.maximum(self._episode_steps, 1) >= self.tracking_success_fraction)
        )
        # Takeoff keeps practicing hover after settling. Remember success until
        # timeout, but a later failure overrides it for the episode outcome.
        takeoff_succeeded = (self.task_ids == 0) & self._success
        self._success = valid & ~failure & (hover_success | track_success | takeoff_succeeded)
        terminated = self.terminated()
        self._marked_for_reset = terminated | truncated
        info = dict(
            task_id=self.task_ids.copy(),
            is_success=self._success.copy(),
            is_failure=valid & failure,
            valid_transition=valid,
            **self.reward_components(),
        )
        obs["t"] = jnp.asarray(self._episode_steps, dtype=jnp.int32)[:, None]
        return obs, self.reward(), terminated, truncated, info

    def render(self):
        reference = np.asarray(self.references()[0])
        draw_line(self.sim, reference, start_size=3.0, end_size=3.0)
        draw_points(self.sim, reference, rgba=np.array([1.0, 0.0, 0.0, 1.0]), size=0.01)
        self.sim.render()


if "DroneSimpleFlight-v0" not in registry:
    register(id="DroneSimpleFlight-v0", vector_entry_point=SimpleFlightEnv)
