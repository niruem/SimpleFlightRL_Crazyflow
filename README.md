# SimpleFlight trajectory tracking

JAX/Flax PPO trainer with the Crazyflow simulator tracked as a Git submodule in `crazyflow/`. The parent repository pins a Crazyflow commit instead of copying its source files.

## Setup

Use Python 3.12–3.13. From this folder:

```bash
git submodule update --init --recursive
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# For the default NVIDIA GPU configuration:
python -m pip install 'jax[cuda12]'
```

Clone this repository with `git clone --recurse-submodules <repository-url>` to fetch Crazyflow automatically. Installing `requirements.txt` also installs the local Crazyflow submodule.

To update the pinned simulator version, first commit or stash any local changes inside `crazyflow/`, then run:

```bash
git submodule update --remote crazyflow
git add crazyflow
git commit -m "Update Crazyflow submodule"
```

## Train

```bash
python -m ppo.scripts.SimpleFlight.train
# CPU alternative (reduce n_envs and batch_size in the config first):
python -m ppo.scripts.SimpleFlight.train --device cpu
```

Edit `ppo/configs/ppo_simple_flight_hyperparams.toml`. This copy uses only trajectory tracking (`task_probabilities = [0, 0, 1, 0]`); evaluation covers enabled tasks only. Other standard settings are preserved, including domain randomization, 4096 training environments and 500 million timesteps. Reduce those training sizes for quick experiments. The policy controls roll, pitch and thrust; yaw is fixed. The actor receives reference offsets, velocity and rotation; the critic also receives episode time.

Training prints progress and evaluation summaries to the terminal. Each run saves `config.toml`, `latest.msgpack` and `best.msgpack` into `ppo/runs/` for checkpoint evaluation.

```bash
python -m ppo.scripts.SimpleFlight.eval ppo/runs/RUN_NAME/best.msgpack
```

`ppo/envs/` contains the standard environment and randomization; `ppo/policies/simple_flight_policy.py` contains the sole policy and Gaussian helpers (Dense layers use Flax default initialization); `ppo/scripts/SimpleFlight/` contains training and its runtime helpers. UWB/ESKF environments, old runs, plotting scripts, notebooks and development environments are excluded. Crazyflow licensing is retained in `LICENSE.crazyflow`.
