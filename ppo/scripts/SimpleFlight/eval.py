"""Evaluate a checkpoint: python -m ppo.scripts.SimpleFlight.eval RUN_DIR/best.msgpack [--render]."""
import os

# Enable JAX array dispatch before any dependency initializes SciPy.
os.environ["SCIPY_ARRAY_API"] = "1"

import argparse
from pathlib import Path

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
import toml
from flax import serialization
from gymnasium.wrappers.vector import ArrayConversion
from crazyflow.envs import NormalizeActions
from ...envs import simple_flight_env
from .environments import environment_class, evaluation_kwargs
from ...policies.simple_flight_policy import ActorCritic, actor_observation
from .device import configure_device
from .logging_utils import format_evaluation


# Observation Flattening
def flatten_obs(obs, actor_dim=None):
    features = np.asarray(actor_observation(obs))
    if actor_dim is None or features.shape[-1] == actor_dim:
        return features
    # Historical UWB schemas appended gyro before covariance diagonals.
    base_dim = sum(obs[key].shape[-1] for key in ("local_samples", "vel", "rotation_matrix"))
    supported_dims = {base_dim}
    if "gyro" in obs:
        supported_dims.add(base_dim + obs["gyro"].shape[-1])
    if actor_dim not in supported_dims or actor_dim > features.shape[-1]:
        raise ValueError(f"Observation has {features.shape[-1]} features; checkpoint expects {actor_dim}")
    return features[..., :actor_dim]


# Evaluation Loop
def evaluate(model, params, config, render=False):
    environment_class(config["env"]["name"])
    # Evaluate tasks enabled in the training configuration.
    from copy import deepcopy
    results = {}
    for task_id, task in enumerate(simple_flight_env.SimpleFlightEnv.TASKS):
        if config["env"]["kwargs"]["task_probabilities"][task_id] == 0:
            continue
        task_config = deepcopy(config)
        probabilities = [0.0] * len(simple_flight_env.SimpleFlightEnv.TASKS)
        probabilities[task_id] = 1.0
        task_config["env"]["kwargs"]["task_probabilities"] = probabilities
        results[task] = _evaluate_episodes(model, params, task_config, render)
    metrics = {key: float(np.mean([result[key] for result in results.values()]))
               for key in next(iter(results.values()))}
    metrics["rmse_3d_m"] = float(np.sqrt(np.mean([r["rmse_3d_m"] ** 2 for r in results.values()])))
    metrics["max_3d_error_m"] = max(r["max_3d_error_m"] for r in results.values())
    metrics["tasks"] = results
    return metrics


def _evaluate_episodes(model, params, config, render=False):
    """Evaluate one episode per world with repeatable initial states.

    Completed worlds are ignored while the remaining worlds finish. This also
    excludes Crazyflow's next-step reset transitions from all metrics.
    """
    # Evaluation settings
    settings = config["evaluation"]
    count    = config["env"]["n_eval_envs"]
    kwargs   = evaluation_kwargs(config)
    # Match the environment's actual success radius in SimpleFlight reports.
    near_tolerance = kwargs["position_tolerance"]

    # Environment setup
    env = gymnasium.make_vec(
        config["env"]["name"],
        num_envs=count,
        **kwargs,
    )
    env = ArrayConversion(
        NormalizeActions(env), env_xp=jnp, target_xp=np, env_device=env.device
    )

    try:
        obs, _ = env.reset(seed=settings["seed"])

        # Episode tracking
        active          = np.ones(count, dtype=bool)
        successes       = np.zeros(count, dtype=bool)
        failures        = np.zeros(count, dtype=bool)
        near_steps      = np.zeros(count, dtype=int)
        episode_steps   = np.zeros(count, dtype=int)
        episode_rewards = np.zeros(count)
        distance_sum    = 0.0
        distance_squared_sum = 0.0
        max_distance = 0.0
        component_sums = {}
        near_count      = 0
        valid_steps     = 0

        # Episode limit
        limit = int(np.ceil(kwargs["max_episode_time"] * kwargs["freq"])) + 2

        # Collect evaluation episodes
        for evaluation_step in range(limit):
            base = env.unwrapped

            def diagnostic(stage, world, action=None):
                states = base.sim.data.states
                return (
                    f"{stage}: task={base.TASKS[base.task_ids[world]]}, world={world}, "
                    f"active={active[world]}, evaluation_step={evaluation_step}, "
                    f"episode_time={episode_steps[world] / kwargs['freq']}, "
                    f"action={action!r}, true_position={np.asarray(states.pos[world, 0])!r}, "
                    f"true_velocity={np.asarray(states.vel[world, 0])!r}, "
                    f"true_quaternion={np.asarray(states.quat[world, 0])!r}, "
                    f"estimated_state={np.asarray(base.estimated_states()[world]) if getattr(base, '_uses_eskf', False) else None!r}, "
                    f"covariance={np.asarray(base.estimated_covariances()[world]) if getattr(base, '_uses_eskf', False) else None!r}"
                )

            actor_obs = flatten_obs(obs, params["actor_net"]["Dense_0"]["kernel"].shape[0])
            bad = ~np.isfinite(actor_obs).all(axis=-1)
            if bad.any():
                raise FloatingPointError(diagnostic("Non-finite policy observation", int(np.flatnonzero(bad)[0])))
            mean, _ = model.apply({"params": params}, jnp.asarray(actor_obs), method=model.actor)
            actions = np.asarray(mean)
            bad = ~np.isfinite(actions).all(axis=-1)
            if bad.any():
                world = int(np.flatnonzero(bad)[0])
                raise FloatingPointError(diagnostic("Non-finite policy action", world, actions[world]))
            try:
                obs, reward, terminated, truncated, info = env.step(actions)
            except (FloatingPointError, ValueError) as error:
                raise FloatingPointError(
                    f"Evaluation step={evaluation_step}, tasks={kwargs['task_probabilities']}: {error}"
                ) from error

            # Distance to the target
            distance = np.asarray(info["position_distance_m"])
            if not np.all(np.isfinite(distance[active])):
                world = int(np.flatnonzero(active & ~np.isfinite(distance))[0])
                raise FloatingPointError(diagnostic("Non-finite evaluation distance", world, actions[world]))

            # Update metrics for active episodes
            near = distance <= near_tolerance
            near_steps += active & near
            episode_steps += active
            # The environment reports task-specific success and failure.
            if "is_success" in info:
                successes |= active & np.asarray(info["is_success"])
                failures |= active & np.asarray(info["is_failure"])
                # A takeoff can settle successfully and fail later while hovering.
                successes &= ~failures
            else:
                successes |= (active & truncated & ~terminated
                              & (near_steps / np.maximum(episode_steps, 1)
                                 >= settings["success_fraction"]))
                failures |= active & terminated
            episode_rewards[active] += reward[active]
            distance_sum += float(distance[active].sum())
            distance_squared_sum += float(np.square(distance[active]).sum())
            max_distance = max(max_distance, float(distance[active].max(initial=0)))
            for name in ("position_reward", "attitude_reward", "velocity_reward"):
                component_sums[name] = component_sums.get(name, 0.0) + float(np.asarray(info[name])[active].sum())
            near_count += int((active & near).sum())
            valid_steps += int(active.sum())

            # Ignore each environment after its first episode ends
            active &= ~(terminated | truncated)

            if render:
                env.render()
            if not active.any():
                break

        if active.any():
            raise RuntimeError("Evaluation episodes exceeded their configured time limit")

        # Aggregate evaluation metrics
        return {
            "mean_distance": distance_sum / valid_steps,
            "rmse_3d_m": float(np.sqrt(distance_squared_sum / valid_steps)),
            "max_3d_error_m": max_distance,
            "episode_duration_s": float(episode_steps.mean() / kwargs["freq"]),
            "timeout_rate": float((~(successes | failures)).mean()),
            **{name: total / valid_steps for name, total in component_sums.items()},
            "time_near_target": near_count / valid_steps,
            "success_rate": float(successes.mean()),
            "failure_rate": float(failures.mean()),
            "episode_reward": float(episode_rewards.mean()),
        }
    finally:
        env.close()


# Checkpoint Loading
def load_checkpoint(checkpoint, device=None):
    checkpoint = Path(checkpoint)
    config = toml.load(checkpoint.parent / "config.toml")
    environment_class(config["env"]["name"])
    configure_device(config, device)
    checkpoint_bytes = checkpoint.read_bytes()
    actor_dim = 12 + 3 * config["env"]["kwargs"]["n_samples"]
    saved = serialization.msgpack_restore(checkpoint_bytes)
    supported_dims = {actor_dim}
    # UWB checkpoints may predate gyro or covariance observations.
    if config["env"]["name"] in ("DroneSimpleFlightUWB-v0", "DroneSimpleFlightUWBExperimental-v0"):
        supported_dims.update((actor_dim + 3, actor_dim + 3 + 9))
    try:
        saved_actor_dim = saved["actor_net"]["Dense_0"]["kernel"].shape[0]
    except (KeyError, IndexError, AttributeError) as error:
        raise ValueError("Checkpoint does not contain a supported SimpleFlight actor") from error
    if saved_actor_dim not in supported_dims:
        raise ValueError(f"Checkpoint actor expects {saved_actor_dim} inputs; supported dimensions for this config: {sorted(supported_dims)}")
    actor_dim = saved_actor_dim
    model = ActorCritic(action_dim=4)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, actor_dim + 1)))["params"]
    if (jax.tree.structure(saved) != jax.tree.structure(template)
            or any(a.shape != b.shape for a, b in zip(jax.tree.leaves(saved), jax.tree.leaves(template)))):
        raise ValueError("Checkpoint does not match the ELU/LayerNorm SimpleFlight policy; start a fresh training run")
    params = serialization.from_bytes(template, checkpoint_bytes)
    return model, params, config


# Checkpoint Evaluation
def main():
    # Command-line arguments
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, help="Override the saved evaluation seed")
    parser.add_argument("--device", choices=("cpu", "gpu"))
    args = parser.parse_args()

    model, params, config = load_checkpoint(args.checkpoint, device=args.device)
    if args.seed is not None:
        config["evaluation"]["seed"] = args.seed

    # Run evaluation
    print(format_evaluation(evaluate(model, params, config, render=args.render)))


if __name__ == "__main__":
    main()
