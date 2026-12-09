import os

# Must precede Flax/Optax/Gymnasium imports, which can initialize SciPy.
# Crazyflow's dynamics use SciPy Rotation with traced JAX arrays.
os.environ["SCIPY_ARRAY_API"] = "1"

from pathlib import Path
from datetime import datetime
from flax import serialization
from contextlib import ExitStack

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from gymnasium.wrappers.vector import ArrayConversion
from crazyflow.envs import NormalizeActions
from ...envs import simple_flight_env
from .environments import environment_class
from crazyflow.utils import enable_cache
import toml
from .eval import evaluate
from .logging_utils import format_evaluation
from ...policies.simple_flight_policy import (
    ActorCritic, training_observation, CONTROLLED_ACTIONS,
    gaussian_log_prob, sample_action,
)

from .device import configure_device
from .learning_rate import LearningRateSchedule

# Hyperparameters
import argparse

config_path = Path(__file__).resolve().parents[2] / "configs/ppo_simple_flight_hyperparams.toml"
device_override = None
initial_checkpoint = None
runs_dir = Path(__file__).resolve().parents[2] / "runs"
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=config_path)
    parser.add_argument("--runs-dir", type=Path, default=runs_dir)
    parser.add_argument("--device", choices=("cpu", "gpu"))
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize policy parameters from a checkpoint")
    args = parser.parse_args()
    runs_dir = args.runs_dir
    config_path = args.config
    device_override = args.device
    initial_checkpoint = args.init_checkpoint
config = toml.load(config_path)
environment_class(config["env"]["name"])

NUM_ENVS        = config["env"]["n_envs"]
ROLLOUT_STEPS   = config["ppo"]["rollout_steps"]
TOTAL_TIMESTEPS = config["ppo"]["total_timesteps"]
BATCH_SIZE      = config["ppo"]["batch_size"]
N_EPOCHS        = config["ppo"]["n_epochs"]
GAMMA           = config["ppo"]["gamma"]
GAE_LAMBDA      = config["ppo"]["gae_lambda"]
CLIP_EPS        = config["ppo"]["clip_eps"]
ENT_COEF        = config["ppo"]["ent_coef"]
VF_COEF         = config["ppo"]["vf_coef"]
MAX_GRAD_NORM   = config["ppo"]["max_grad_norm"]
LR              = config["ppo"]["lr"]
LR_SCHEDULE     = LearningRateSchedule(config["ppo"])
CRITIC_LR_MULTIPLIER = config["ppo"].get("critic_lr_multiplier", 1.0)
if isinstance(CRITIC_LR_MULTIPLIER, bool) or not isinstance(CRITIC_LR_MULTIPLIER, (int, float)) or not np.isfinite(CRITIC_LR_MULTIPLIER) or CRITIC_LR_MULTIPLIER < 0:
    raise ValueError("ppo.critic_lr_multiplier must be finite and nonnegative")
RESET_CRITIC_ON_INIT = config["ppo"].get("reset_critic_on_init", False)
if not isinstance(RESET_CRITIC_ON_INIT, bool):
    raise ValueError("ppo.reset_critic_on_init must be a boolean")
SATURATION_COEF = config["ppo"].get("saturation_coef", 0.0)
SATURATION_SOFT_LIMIT = np.asarray(
    config["ppo"].get("saturation_soft_limit", 0.9), dtype=np.float32
)
if not np.isfinite(SATURATION_COEF) or SATURATION_COEF < 0:
    raise ValueError("ppo.saturation_coef must be finite and nonnegative")
if (SATURATION_SOFT_LIMIT.shape not in ((), (4,))
        or not np.isfinite(SATURATION_SOFT_LIMIT).all()
        or np.any(SATURATION_SOFT_LIMIT < 0)
        or np.any(SATURATION_SOFT_LIMIT >= 1)):
    raise ValueError(
        "ppo.saturation_soft_limit must be a scalar or [roll, pitch, yaw, thrust] "
        "vector with finite normalized limits in [0, 1)"
    )


def saturation_loss(mean, soft_limit, log_std=None, sample_valid=None):
    """Expected two-sided hinge on normalized Gaussian actions, summed per action.

    Average penalties over the batch, not actions before the hinge. Integrating
    the Gaussian analytically gives gradients to both mean and exploration std.
    Without log_std, evaluate the deterministic policy's hinge instead.
    """
    soft_limit = jnp.asarray(soft_limit)
    if log_std is None:
        penalty = jax.nn.relu(jnp.abs(mean) - soft_limit)
    else:
        std = jnp.exp(log_std)

        def expected_hinge(offset):
            # E[max(0, X)] = offset * Phi(offset/std) + std * phi(offset/std).
            z = offset / std
            density = jnp.exp(-0.5 * jnp.square(z)) / jnp.sqrt(2 * jnp.pi)
            return jnp.maximum(offset * jax.scipy.special.ndtr(z) + std * density, 0.0)

        penalty = expected_hinge(mean - soft_limit) + expected_hinge(-mean - soft_limit)
    per_sample = jnp.sum(penalty, axis=-1)
    if sample_valid is None:
        return jnp.mean(per_sample)
    return jnp.sum(jnp.where(sample_valid, per_sample, 0.0)) / jnp.maximum(sample_valid.sum(), 1)


# GAE Computation
def compute_gae(rewards, values, dones, terminated, last_value, valid, gamma=GAMMA, lam=GAE_LAMBDA):
    """
    rewards, values, dones, terminated: (rollout_steps, num_envs)
    last_value:                         (num_envs,)
    
    dones = terminated OR truncated (for cutting off advantage propagation)
    terminated = episode truly ended (for bootstrapping in delta)
    valid = false for the next-step reset transition; keep its observation
    value available for bootstrapping the preceding time-limit transition.
    
    Returns advantages and returns, same shape.
    """
    advantages = np.zeros_like(rewards)
    last_gae = 0.0

    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        
        # Use terminated for bootstrapping in delta (don't bootstrap if episode ended)
        nextnonterminal = 1.0 - terminated[t]
        delta = rewards[t] + gamma * next_value * nextnonterminal - values[t]
        
        # Use done (terminated OR truncated) for GAE lambda masking
        nextdone = 1.0 - dones[t]
        last_gae = np.where(valid[t], delta + gamma * lam * nextdone * last_gae, 0.0)
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


# PPO Loss
@jax.jit
def ppo_update(train_state, obs_b, act_b, logp_old_b, adv_b, ret_b, old_value_b=None,
               sample_valid=None):
    """Single minibatch gradient step, excluding any padded samples."""
    if sample_valid is None:
        sample_valid = jnp.ones(obs_b.shape[0], dtype=bool)

    def batch_mean(values):
        # Reduce non-batch dimensions first (e.g. entropy over actions).
        if values.ndim > 1:
            values = values.mean(axis=tuple(range(1, values.ndim)))
        return jnp.sum(jnp.where(sample_valid, values, 0.0)) / jnp.maximum(sample_valid.sum(), 1)

    def loss_fn(params):
        mean, log_std, value = train_state.apply_fn({"params": params}, obs_b)
        log_prob = gaussian_log_prob(act_b, mean, log_std)[..., CONTROLLED_ACTIONS].sum(-1)  # sum over action dims

        # Policy loss (clipped surrogate)
        logratio = log_prob - logp_old_b
        ratio = jnp.exp(logratio)
        adv_mean = batch_mean(adv_b)
        adv_std = jnp.sqrt(batch_mean(jnp.square(adv_b - adv_mean)))
        adv_norm = (adv_b - adv_mean) / (adv_std + 1e-8)
        pg_loss1 = -adv_norm * ratio
        pg_loss2 = -adv_norm * jnp.clip(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)
        policy_loss = batch_mean(jnp.maximum(pg_loss1, pg_loss2))

        # Value loss with optional clipping
        value = jnp.reshape(value, (-1,)) if value.ndim > 1 else value
        if old_value_b is not None:
            # Clipped value loss (more stable)
            v_loss_unclipped = (value - ret_b) ** 2
            v_clipped = old_value_b + jnp.clip(value - old_value_b, -CLIP_EPS, CLIP_EPS)
            v_loss_clipped = (v_clipped - ret_b) ** 2
            v_loss = 0.5 * batch_mean(jnp.maximum(v_loss_unclipped, v_loss_clipped))
        else:
            # Unclipped value loss
            v_loss = 0.5 * batch_mean((value - ret_b) ** 2)

        # Entropy bonus (averaged over both batch and action dims)
        entropy = batch_mean(0.5 * (jnp.log(2 * jnp.pi * jnp.e) + 2 * log_std[..., CONTROLLED_ACTIONS]))

        sat_loss = saturation_loss(mean, SATURATION_SOFT_LIMIT, log_std, sample_valid)
        total_loss = (policy_loss + VF_COEF * v_loss - ENT_COEF * entropy
                      + SATURATION_COEF * sat_loss)
        return total_loss

    loss, grads = jax.value_and_grad(loss_fn)(train_state.params)
    train_state = train_state.apply_gradients(grads=grads)
    return train_state, loss


# Training Loop
def _train(resources):
    print(f"Using JAX device: {configure_device(config, device_override)}")
    enable_cache()
    seed = config["ppo"].get("seed", 42)
    config["ppo"]["seed"] = seed
    key = jax.random.PRNGKey(seed)
    shuffle_rng = np.random.default_rng(seed)

    # Environment setup
    envs = gymnasium.make_vec(
        config["env"]["name"],
        num_envs=NUM_ENVS,
        **config["env"]["kwargs"],
    )
    envs = ArrayConversion(
        NormalizeActions(envs), env_xp=jnp, target_xp=np, env_device=envs.device
    )

    resources.callback(envs.close)
    obs_np, _ = envs.reset(seed=seed)
    obs_np_flat = np.asarray(training_observation(obs_np))
    obs_dim    = obs_np_flat.shape[-1] # Actor features plus the episode timestep
    action_dim = 4  # crazyflow attitude control: roll, pitch, yaw, thrust

    # Network & optimizer
    model = ActorCritic(action_dim=action_dim)
    key, init_key = jax.random.split(key)
    dummy_obs = jnp.zeros((1, obs_dim))
    params = model.init(init_key, dummy_obs)["params"]
    initialization_details = None
    if initial_checkpoint is not None:
        from .checkpoint import initialize_from_checkpoint
        params, initialization_details = initialize_from_checkpoint(
            params, initial_checkpoint, config, reset_critic=RESET_CRITIC_ON_INIT)
        print(f"Loaded policy parameters from {initial_checkpoint}")
        print(f"Actor inputs: {initialization_details['source_actor_inputs']} -> "
              f"{initialization_details['target_actor_inputs']}; optimizer and counters start fresh")
        if RESET_CRITIC_ON_INIT:
            print("Critic parameters initialized from scratch")

    tx = optax.chain(
        optax.clip_by_global_norm(MAX_GRAD_NORM),
        optax.inject_hyperparams(optax.adam)(learning_rate=LR_SCHEDULE(0)),
        optax.masked(optax.scale(CRITIC_LR_MULTIPLIER),
                     lambda params: jax.tree.map_with_path(
                         lambda path, _: path[0].key == "critic_net", params)),
    )
    train_state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)

    # Rollout buffers (numpy for speed)
    obs_buf     = np.zeros((ROLLOUT_STEPS, NUM_ENVS, obs_dim),    dtype=np.float32)
    act_buf     = np.zeros((ROLLOUT_STEPS, NUM_ENVS, action_dim), dtype=np.float32)
    logp_buf    = np.zeros((ROLLOUT_STEPS, NUM_ENVS),             dtype=np.float32)
    rew_buf     = np.zeros((ROLLOUT_STEPS, NUM_ENVS),             dtype=np.float32)
    done_buf    = np.zeros((ROLLOUT_STEPS, NUM_ENVS),             dtype=np.float32)
    terminated_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS),          dtype=np.float32)
    val_buf     = np.zeros((ROLLOUT_STEPS, NUM_ENVS),             dtype=np.float32)

    pending_reset = np.zeros(NUM_ENVS, dtype=bool)
    valid_buf = np.zeros((ROLLOUT_STEPS, NUM_ENVS), dtype=bool)
    run_prefix = {"DroneSimpleFlightUWB-v0": "simple_flight_uwb",
                  "DroneSimpleFlightUWBExperimental-v0": "simple_flight_uwb_experimental"}.get(
                      config["env"]["name"], "simple_flight")
    run_dir = runs_dir / datetime.now().strftime(run_prefix + "_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    (run_dir / "config.toml").write_text(toml.dumps(config))
    print(f"Saving run to {run_dir}")
    interval = config["evaluation"]["interval_timesteps"]
    if interval <= 0:
        raise ValueError("evaluation.interval_timesteps must be positive")
    next_eval = interval
    best_score = (-np.inf, -np.inf)
    timestep = 0
    update = 0

    while timestep < TOTAL_TIMESTEPS:
        # Collect rollout
        for t in range(ROLLOUT_STEPS):
            obs_jax = jnp.asarray(obs_np_flat)

            key, action_key = jax.random.split(key)
            mean, log_std, value = model.apply({"params": train_state.params}, obs_jax)
            action_jax = sample_action(mean, log_std, action_key).at[..., 2].set(0.0)
            
            log_prob   = gaussian_log_prob(action_jax, mean, log_std)[..., CONTROLLED_ACTIONS].sum(-1)

            action_np = np.asarray(action_jax)

            valid_buf[t] = ~pending_reset
            obs_np_next, reward_np, terminated_np, truncated_np, info = envs.step(action_np)
            done_np = np.logical_or(terminated_np, truncated_np).astype(np.float32)
            pending_reset = done_np.astype(bool)
            terminated_np = terminated_np.astype(np.float32)

            obs_buf[t]  = obs_np_flat
            act_buf[t]  = action_np
            logp_buf[t] = np.asarray(log_prob)
            rew_buf[t]  = reward_np
            done_buf[t] = done_np
            terminated_buf[t] = terminated_np
            val_buf[t]  = np.asarray(value)

            # Flatten the next observation
            obs_np_flat = np.asarray(training_observation(obs_np_next))
            obs_np = obs_np_next

        # Bootstrap last value for GAE
        last_val = np.asarray(
            model.apply({"params": train_state.params}, jnp.asarray(obs_np_flat))[2]
        )
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, terminated_buf, last_val, valid_buf)

        # PPO update epochs
        total_samples = NUM_ENVS * ROLLOUT_STEPS

        # Flatten (rollout_steps, num_envs, ...) → (total_samples, ...)
        obs_flat  = obs_buf.reshape(total_samples, obs_dim)
        act_flat  = act_buf.reshape(total_samples, action_dim)
        logp_flat = logp_buf.reshape(total_samples)
        adv_flat  = advantages.reshape(total_samples)
        ret_flat  = returns.reshape(total_samples)
        val_flat  = val_buf.reshape(total_samples)

        keep = valid_buf.reshape(-1)
        obs_flat, act_flat, logp_flat, adv_flat, ret_flat, val_flat = (
            array[keep] for array in
            (obs_flat, act_flat, logp_flat, adv_flat, ret_flat, val_flat)
        )
        total_samples = int(keep.sum())
        if total_samples == 0:
            continue
        timestep += total_samples

        learning_rate = LR_SCHEDULE(timestep)
        # Change the injected rate without resetting Adam's moments or step count.
        clip_state, adam_state, critic_scale_state = train_state.opt_state
        adam_state = adam_state._replace(hyperparams={
            **adam_state.hyperparams,
            "learning_rate": jnp.asarray(learning_rate, dtype=jnp.float32),
        })
        train_state = train_state.replace(opt_state=(clip_state, adam_state, critic_scale_state))

        for _ in range(N_EPOCHS):
            perm = shuffle_rng.permutation(total_samples)
            for start in range(0, total_samples, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                valid_count = len(idx)
                # Reset filtering changes the final minibatch size each rollout.
                # Keep one JIT shape; repeat a finite sample and mask its copies.
                sample_valid = np.arange(BATCH_SIZE) < valid_count
                idx = np.pad(idx, (0, BATCH_SIZE - valid_count), mode="edge")
                train_state, loss = ppo_update(
                    train_state,
                    jnp.asarray(obs_flat[idx]),
                    jnp.asarray(act_flat[idx]),
                    jnp.asarray(logp_flat[idx]),
                    jnp.asarray(adv_flat[idx]),
                    jnp.asarray(ret_flat[idx]),
                    jnp.asarray(val_flat[idx]),
                    jnp.asarray(sample_valid),
                )

        if update % 10 == 0:
            mean_ret  = ret_flat.mean()
            mean_rew  = rew_buf[valid_buf].mean()
            print(f"[{timestep:>8}] mean_reward={mean_rew:.3f}  mean_return={mean_ret:.3f}  loss={float(loss):.4f}")

        if timestep >= next_eval or timestep >= TOTAL_TIMESTEPS:
            payload = serialization.to_bytes(train_state.params)
            (run_dir / "latest.msgpack").write_bytes(payload)
            metrics = evaluate(model, train_state.params, config)
            print(format_evaluation(metrics, f"Evaluation at {timestep:,} steps"), flush=True)
            score = (metrics["success_rate"], -metrics["mean_distance"])
            if score > best_score:
                best_score = score
                (run_dir / "best.msgpack").write_bytes(payload)
            next_eval = (timestep // interval + 1) * interval
        update += 1

    (run_dir / "latest.msgpack").write_bytes(serialization.to_bytes(train_state.params))



def main():
    with ExitStack() as resources:
        _train(resources)


if __name__ == "__main__":
    main()
