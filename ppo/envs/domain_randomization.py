import jax
import jax.numpy as jnp
from jax import Array

from crazyflow.sim.data import SimData
from crazyflow.utils import leaf_replace


# Uniform multiplicative half-ranges around the nominal dynamics parameters.
RANDOMIZATION_AMOUNTS = {
    "mass": 0.01,
    "inertia": 0.05,
    "drag": 0.05,
    "thrust_dyn_coef": 0.05,
    "acc_coef": 0.0,
    "cmd_f_coef": 0.05,
    "rpy_coef": 0.05,
    "rpy_rates_coef": 0.05,
    "cmd_rpy_coef": 0.05,
}


@jax.jit
def randomize_mass(data: SimData, default_data: SimData, mask: Array | None = None) -> SimData:
    key, mass_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))  # Make sure to update the rng_key
    # The default mass (1,) is shared by all drones. Scaling it to (n_worlds, n_drones, 1) gives
    # every drone its own mass.
    shape = (data.core.n_worlds, data.core.n_drones, 1)
    amount = RANDOMIZATION_AMOUNTS["mass"]
    scale = jax.random.uniform(mass_key, shape, minval=1 - amount, maxval=1 + amount)
    mass = default_data.params.mass * scale
    return data.replace(params=leaf_replace(data.params, mask, mass=mass))


@jax.jit
def randomize_inertia(data: SimData, default_data: SimData, mask: Array | None = None) -> SimData:
    key, inertia_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))
    shape = (data.core.n_worlds, data.core.n_drones, 3, 3)  # Randomize J across worlds
    amount = RANDOMIZATION_AMOUNTS["inertia"]
    scale = jax.random.uniform(inertia_key, shape, minval=1 - amount, maxval=1 + amount)
    J = default_data.params.J * scale
    return data.replace(params=leaf_replace(data.params, mask, J=J, J_inv=jnp.linalg.inv(J)))

# Commented out randomizers only applicable to the first-principles model

# @jax.jit
# def randomize_thrust_curve(
#     data: SimData, default_data: SimData, mask: Array | None = None
# ) -> SimData:
#     key, thrust_key = jax.random.split(data.core.rng_key)
#     data = data.replace(core=data.core.replace(rng_key=key))
#     # The default thrust curve coefficients are shared by all drones and motors with shape (1, 3).
#     # Multiplying them with a (n_worlds, n_drones, 4, 3) scale gives every motor its own curve.
#     shape = (data.core.n_worlds, data.core.n_drones, 4, 3)
#     amount = 0.05
#     scale = jax.random.uniform(thrust_key, shape, minval=1 - amount, maxval=1 + amount)
#     rpm2thrust = default_data.params.rpm2thrust * scale
#     return data.replace(params=leaf_replace(data.params, mask, rpm2thrust=rpm2thrust))


# @jax.jit
# def randomize_torque_curve(
#     data: SimData, default_data: SimData, mask: Array | None = None
# ) -> SimData:
#     key, torque_key = jax.random.split(data.core.rng_key)
#     data = data.replace(core=data.core.replace(rng_key=key))
#     shape = (data.core.n_worlds, data.core.n_drones, 4, 3)  # 3 per motor, so (N, M, 4, 3)
#     amount = 0.1
#     scale = jax.random.uniform(torque_key, shape, minval=1 - amount, maxval=1 + amount)
#     rpm2torque = default_data.params.rpm2torque * scale
#     return data.replace(params=leaf_replace(data.params, mask, rpm2torque=rpm2torque))


# @jax.jit
# def randomize_rotor_dynamics(
#     data: SimData, default_data: SimData, mask: Array | None = None
# ) -> SimData:
#     key, rotor_key = jax.random.split(data.core.rng_key)
#     data = data.replace(core=data.core.replace(rng_key=key))
#     shape = (data.core.n_worlds, data.core.n_drones, 4, 4)
#     amount = 0.05
#     scale = jax.random.uniform(rotor_key, shape, minval=1 - amount, maxval=1 + amount)
#     rotor_dyn_coef = default_data.params.rotor_dyn_coef * scale
#     return data.replace(params=leaf_replace(data.params, mask, rotor_dyn_coef=rotor_dyn_coef))


# @jax.jit
# def randomize_prop_inertia(
#     data: SimData, default_data: SimData, mask: Array | None = None
# ) -> SimData:
#     key, prop_key = jax.random.split(data.core.rng_key)
#     data = data.replace(core=data.core.replace(rng_key=key))
#     # Default propeller inertia is shared by all drones and motors with shape (1,). Using
#     # (n_worlds, n_drones, 4) gives every propeller its own inertia.
#     shape = (data.core.n_worlds, data.core.n_drones, 4)
#     amount = 0.2
#     scale = jax.random.uniform(prop_key, shape, minval=1 - amount, maxval=1 + amount)
#     prop_inertia = default_data.params.prop_inertia * scale
#     return data.replace(params=leaf_replace(data.params, mask, prop_inertia=prop_inertia))


# @jax.jit
# def randomize_arm_length(
#     data: SimData, default_data: SimData, mask: Array | None = None
# ) -> SimData:
#     key, arm_key = jax.random.split(data.core.rng_key)
#     data = data.replace(core=data.core.replace(rng_key=key))
#     shape = (data.core.n_worlds, data.core.n_drones, 4)  # Same as for propeller inertia
#     amount = 0.01
#     scale = jax.random.uniform(arm_key, shape, minval=1 - amount, maxval=1 + amount)
#     L = default_data.params.L * scale
#     return data.replace(params=leaf_replace(data.params, mask, L=L))


@jax.jit
def randomize_drag(data: SimData, default_data: SimData, mask: Array | None = None) -> SimData:
    key, drag_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))
    shape = (data.core.n_worlds, data.core.n_drones, 3, 3)
    amount = RANDOMIZATION_AMOUNTS["drag"]
    scale = jax.random.uniform(drag_key, shape, minval=1 - amount, maxval=1 + amount)
    drag_matrix = default_data.params.drag_matrix * scale
    return data.replace(params=leaf_replace(data.params, mask, drag_matrix=drag_matrix))


@jax.jit
def randomize_thrust_dyn_coef(
    data: SimData, default_data: SimData, mask: Array | None = None
) -> SimData:
    """Scale the nominal thrust dynamics coefficient by its configured range."""
    key, parameter_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))
    shape = (data.core.n_worlds, data.core.n_drones, 1)
    amount = RANDOMIZATION_AMOUNTS["thrust_dyn_coef"]
    # amount = 0.1
    scale = jax.random.uniform(parameter_key, shape, minval=1 - amount, maxval=1 + amount)
    thrust_dyn_coef = default_data.params.thrust_dyn_coef * scale
    return data.replace(params=leaf_replace(data.params, mask, thrust_dyn_coef=thrust_dyn_coef))


@jax.jit
def randomize_acc_coef(
    data: SimData, default_data: SimData, mask: Array | None = None
) -> SimData:
    """Scale the nominal force offset (a zero nominal offset remains zero) by ±10%."""
    key, parameter_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))
    shape = (data.core.n_worlds, data.core.n_drones, 1)
    amount = RANDOMIZATION_AMOUNTS["acc_coef"]
    scale = jax.random.uniform(parameter_key, shape, minval=1 - amount, maxval=1 + amount)
    acc_coef = default_data.params.acc_coef * scale
    return data.replace(params=leaf_replace(data.params, mask, acc_coef=acc_coef))


@jax.jit
def randomize_cmd_f_coef(
    data: SimData, default_data: SimData, mask: Array | None = None
) -> SimData:
    """Scale the nominal thrust gain by ±10%."""
    key, parameter_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))
    shape = (data.core.n_worlds, data.core.n_drones, 1)
    amount = RANDOMIZATION_AMOUNTS["cmd_f_coef"]
    # amount = 0.1
    scale = jax.random.uniform(parameter_key, shape, minval=1 - amount, maxval=1 + amount)
    cmd_f_coef = default_data.params.cmd_f_coef * scale
    return data.replace(params=leaf_replace(data.params, mask, cmd_f_coef=cmd_f_coef))


@jax.jit
def randomize_rpy_coef(
    data: SimData, default_data: SimData, mask: Array | None = None
) -> SimData:
    """Scale the nominal attitude restoring coefficients by ±10%."""
    key, parameter_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))
    shape = (data.core.n_worlds, data.core.n_drones, 3)
    amount = RANDOMIZATION_AMOUNTS["rpy_coef"]
    scale = jax.random.uniform(parameter_key, shape, minval=1 - amount, maxval=1 + amount)
    rpy_coef = default_data.params.rpy_coef * scale
    return data.replace(params=leaf_replace(data.params, mask, rpy_coef=rpy_coef))


@jax.jit
def randomize_rpy_rates_coef(
    data: SimData, default_data: SimData, mask: Array | None = None
) -> SimData:
    """Scale the nominal attitude damping coefficients by ±10%."""
    key, parameter_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))
    shape = (data.core.n_worlds, data.core.n_drones, 3)
    amount = RANDOMIZATION_AMOUNTS["rpy_rates_coef"]
    scale = jax.random.uniform(parameter_key, shape, minval=1 - amount, maxval=1 + amount)
    rpy_rates_coef = default_data.params.rpy_rates_coef * scale
    return data.replace(params=leaf_replace(data.params, mask, rpy_rates_coef=rpy_rates_coef))


@jax.jit
def randomize_cmd_rpy_coef(
    data: SimData, default_data: SimData, mask: Array | None = None
) -> SimData:
    """Scale the nominal attitude command gains by ±10%."""
    key, parameter_key = jax.random.split(data.core.rng_key)
    data = data.replace(core=data.core.replace(rng_key=key))
    shape = (data.core.n_worlds, data.core.n_drones, 3)
    amount = RANDOMIZATION_AMOUNTS["cmd_rpy_coef"]
    scale = jax.random.uniform(parameter_key, shape, minval=1 - amount, maxval=1 + amount)
    cmd_rpy_coef = default_data.params.cmd_rpy_coef * scale
    return data.replace(params=leaf_replace(data.params, mask, cmd_rpy_coef=cmd_rpy_coef))


RANDOMIZERS = (
    randomize_mass, randomize_inertia, randomize_drag,
)


SO_RPY_ROTOR_DRAG_RANDOMIZERS = (
    randomize_mass, randomize_inertia, randomize_drag,
    randomize_thrust_dyn_coef, randomize_acc_coef, randomize_cmd_f_coef,
    randomize_rpy_coef, randomize_rpy_rates_coef, randomize_cmd_rpy_coef,
)
