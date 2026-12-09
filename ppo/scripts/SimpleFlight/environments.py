"""Register supported flight environments; load ESKF only when requested."""
from ...envs.simple_flight_env import SimpleFlightEnv

ENV_NAMES = ("DroneSimpleFlight-v0",)


def evaluation_kwargs(config):
    """Evaluate nominal dynamics and initial states, including mission plots."""
    kwargs = dict(config["env"]["kwargs"])
    kwargs.update(
        domain_randomization=False,
        initial_position_perturbation=0.0,
        initial_attitude_perturbation=0.0,
        initial_velocity_perturbation=0.0,
    )
    return kwargs


def environment_class(name):
    if name == "DroneSimpleFlight-v0":
        return SimpleFlightEnv
    raise ValueError(f"Expected one of {ENV_NAMES}, got {name!r}")
