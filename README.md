# SimpleFlight trajectory tracking

JAX/Flax PPO trainer with the Crazyflow simulator [[1]](#reference-1), tracked as a Git submodule in `crazyflow/`, based on the SimpleFlight approach [[2]](#reference-2). Policy sends RPYT setpoints to an inner-loop Mellinger controller, using the Crazyswarm2 ROS2 middleware.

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

## Train

```bash
python -m ppo.scripts.SimpleFlight.train
# CPU alternative (reduce n_envs and batch_size in the config first):
python -m ppo.scripts.SimpleFlight.train --device cpu
```

Edit `ppo/configs/ppo_simple_flight_hyperparams.toml` to modify hyperparameters. The policy controls roll, pitch and thrust; yaw is fixed. The actor receives reference offsets, velocity and rotation; the critic also receives episode time.

Training prints progress and evaluation summaries to the terminal. Each run saves `config.toml`, `latest.msgpack` and `best.msgpack` into `ppo/runs/` for checkpoint evaluation.

```bash
python -m ppo.scripts.SimpleFlight.eval ppo/runs/RUN_NAME/best.msgpack
```

`ppo/envs/` contains the standard environment and randomization; `ppo/policies/simple_flight_policy.py` contains the sole policy and Gaussian helpers (Dense layers use Flax default initialization); `ppo/scripts/SimpleFlight/` contains training and its runtime helpers. UWB/ESKF environments, old runs, plotting scripts, notebooks and development environments are excluded. Crazyflow licensing is retained in `LICENSE.crazyflow`.

## Real-world trial

Trial `plcytraj_1797259382099936239` was carried out in real life to test trajectory tracking on physical hardware, achieved with very minor config changes. Feel free to experiment and suggest better hyperparameters for better runs.

The plots compare the desired trajectory with the position measured by motion capture. Over the approximately 22.5-second recording, the 3D position RMSE was **0.1121 m** (X: 0.0478 m, Y: 0.0498 m, Z: 0.0883 m), calculated over all recorded control steps, including takeoff and landing.

![Desired and motion-capture-measured trajectories in 3D for the real-world trial](docs/images/plcytraj_1797259382099936239/tracking_3d.png)

![Desired and measured X, Y and Z positions over time, with tracking error for the real-world trial](docs/images/plcytraj_1797259382099936239/tracking.png)

## References

<a id="reference-1"></a>
[1] Martin Schuck, Marcel P. Rath, Yufei Hua, Abhishek Goudar, SiQi Zhou, and Angela P. Schoellig. **Crazyflow: An Accurate, GPU-Accelerated, Differentiable Drone Simulator in JAX.** arXiv:2606.01478, 2026. https://arxiv.org/abs/2606.01478

<a id="reference-2"></a>
[2] Jiayu Chen, Chao Yu, Yuqing Xie, Feng Gao, Yinuo Chen, Shu'ang Yu, Wenhao Tang, Shilong Ji, Mo Mu, Yi Wu, Huazhong Yang, and Yu Wang. **What Matters in Learning A Zero-Shot Sim-to-Real RL Policy for Quadrotor Control? A Comprehensive Study.** arXiv:2412.11764, 2025. https://arxiv.org/abs/2412.11764
