"""Select the same JAX backend for the policy and simulation."""
import jax


def configure_device(config, override=None):
    device = override or config["env"]["kwargs"].get("device", "cpu")
    if device not in ("cpu", "gpu"):
        raise ValueError("device must be 'cpu' or 'gpu'")
    try:
        selected = jax.devices(device)[0]
    except RuntimeError as exc:
        raise RuntimeError(
            f"Requested JAX {device} backend is unavailable. For GPU execution, use "
            "a CUDA-enabled JAX environment and a compatible NVIDIA driver; "
            "otherwise select --device cpu."
        ) from exc
    jax.config.update("jax_default_device", selected)
    config["env"]["kwargs"]["device"] = device
    return selected
