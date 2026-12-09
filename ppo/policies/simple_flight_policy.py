"""Separate actor and time-conditioned critic for SimpleFlight."""
import jax
import jax.numpy as jnp
from flax import linen as nn


def gaussian_log_prob(action, mean, log_std):
    """Return per-action Gaussian log probabilities for training."""
    std = jnp.exp(log_std)
    return -0.5 * (((action - mean) / std) ** 2 + 2 * log_std + jnp.log(2 * jnp.pi))


def sample_action(mean, log_std, key):
    """Sample an unclipped Gaussian action; the caller fixes yaw to zero."""
    return mean + jnp.exp(log_std) * jax.random.normal(key, shape=mean.shape)


CONTROLLED_ACTIONS = jnp.array([0, 1, 3])  # roll, pitch, thrust; yaw is fixed


ACTOR_KEYS = ("local_samples", "vel", "rotation_matrix")


def actor_observation(obs):
    """Reference displacements, velocity, rotation, then optional measured gyro and ESKF variances."""
    keys = ACTOR_KEYS + tuple(key for key in ("gyro", "covariance_diag") if key in obs)
    return jnp.concatenate([jnp.asarray(obs[key]) for key in keys], axis=-1)


def training_observation(obs):
    actor = actor_observation(obs)
    return jnp.concatenate((actor, jnp.asarray(obs["t"], dtype=actor.dtype)), axis=-1)


class Actor(nn.Module):
    action_dim: int = 4

    @nn.compact
    def __call__(self, obs):
        x = obs
        for _ in range(3):
            x = nn.Dense(256)(x)
            x = nn.elu(nn.LayerNorm()(x))
        mean = nn.Dense(self.action_dim)(x)
        log_std = nn.Dense(self.action_dim)(x)
        log_std = -5.0 + 3.5 * (nn.tanh(log_std) + 1.0)
        # Retain checkpoint tensor shapes while removing yaw from the policy.
        return mean.at[..., 2].set(0.0), log_std.at[..., 2].set(-20.0)


class Critic(nn.Module):
    @nn.compact
    def __call__(self, obs):
        x = obs
        for _ in range(3):
            x = nn.Dense(256)(x)
            x = nn.elu(nn.LayerNorm()(x))
        return nn.Dense(1)(x).squeeze(-1)


class ActorCritic(nn.Module):
    action_dim: int = 4

    def setup(self):
        self.actor_net = Actor(self.action_dim)
        self.critic_net = Critic()

    def actor(self, actor_obs):
        """Inference receives actor features using the checkpoint observation schema."""
        return self.actor_net(actor_obs)

    def __call__(self, training_obs):
        """Training input appends the raw discrete episode timestep."""
        mean, log_std = self.actor(training_obs[..., :-1])
        return mean, log_std, self.critic_net(training_obs)
