"""Transfer compatible SimpleFlight actor/critic parameters between observation schemas."""
from pathlib import Path
import tomllib

from flax import serialization
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np

from .environments import ENV_NAMES


def _features(config, actor_dim):
    kwargs = config['env']['kwargs']
    base = 3 * kwargs.get('n_samples', 10) + 12
    extras = actor_dim - base
    optional = {0: (), 3: ('gyro',), 9: ('covariance_diag',),
                12: ('gyro', 'covariance_diag')}
    if extras not in optional:
        raise ValueError(f'Unsupported checkpoint observation dimension: {actor_dim}; '
                         f'expected {base} base inputs and optional gyro/covariance')
    result = [('base', i) for i in range(base)]
    for name in optional[extras]:
        result.extend((name, i) for i in range(3 if name == 'gyro' else 9))
    return result


def initialize_from_checkpoint(template, checkpoint, target_config, *, reset_critic=False):
    """Restore all weights, remapping only the actor/critic input-layer rows.

    Shared observation inputs retain their weights; new inputs have zero weights.
    In the critic, time is always mapped to the final row. Optimizer state is
    intentionally outside this operation.
    """
    checkpoint = Path(checkpoint)
    with (checkpoint.parent / 'config.toml').open('rb') as stream:
        source_config = tomllib.load(stream)
    source_env = source_config['env']['name']
    target_env = target_config['env']['name']
    if source_env not in ENV_NAMES or target_env not in ENV_NAMES:
        raise ValueError('Checkpoint transfer requires SimpleFlight environments')
    source_kwargs = source_config['env']['kwargs']
    target_kwargs = target_config['env']['kwargs']
    for name, default in (('n_samples', 10), ('samples_dt', 0.1)):
        if source_kwargs.get(name, default) != target_kwargs.get(name, default):
            raise ValueError(f'Checkpoint and target must use the same {name}')
    saved = serialization.msgpack_restore(checkpoint.read_bytes())
    expected = flatten_dict(serialization.to_state_dict(template))
    restored = flatten_dict(saved)
    if restored.keys() != expected.keys():
        raise ValueError('Checkpoint architecture does not match the configured SimpleFlight policy')
    actor_path = ('actor_net', 'Dense_0', 'kernel')
    critic_path = ('critic_net', 'Dense_0', 'kernel')
    source_dim = restored[actor_path].shape[0]
    target_dim = expected[actor_path].shape[0]
    source_features = _features(source_config, source_dim)
    target_features = _features(target_config, target_dim)
    if restored[critic_path].shape[0] != source_dim + 1:
        raise ValueError('Checkpoint critic must append one timestep input')
    for path, value in expected.items():
        if reset_critic and path[0] == 'critic_net':
            restored[path] = value
            continue
        source = np.asarray(restored[path])
        if path in (actor_path, critic_path):
            if source.ndim != 2 or source.shape[1:] != value.shape[1:]:
                raise ValueError(f'Checkpoint parameter shape mismatch: {"/".join(path)}')
            before, after = source_features, target_features
            if path == critic_path:
                before = before + [('t', 0)]
                after = after + [('t', 0)]
            lookup = {feature: i for i, feature in enumerate(before)}
            mapped = np.zeros(value.shape, dtype=source.dtype)
            for row, feature in enumerate(after):
                if feature in lookup:
                    mapped[row] = source[lookup[feature]]
            restored[path] = mapped
        elif source.shape != value.shape:
            raise ValueError(f'Checkpoint parameter shape mismatch: {"/".join(path)}')
    params = serialization.from_state_dict(template, unflatten_dict(restored))
    details = {
        'checkpoint': str(checkpoint.resolve()),
        'source_environment': source_env,
        'target_environment': target_env,
        'source_actor_inputs': source_dim,
        'target_actor_inputs': target_dim,
        'added_inputs': sorted(set(name for name, _ in target_features) -
                               set(name for name, _ in source_features)),
        'removed_inputs': sorted(set(name for name, _ in source_features) -
                                 set(name for name, _ in target_features)),
        'new_input_weights': 'zero',
        'optimizer_reset': True,
        'critic_reset': reset_critic,
        'timestep_counter_reset': True,
    }
    return jax.tree.map(jnp.asarray, params), details
