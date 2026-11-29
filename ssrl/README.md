# SSRL

Contains our implementation for Semi-structured Reinforcement Learning (SSRL). Go1 physics runs in MuJoCo MJX; the training code was forked from the [Brax repository](https://github.com/google/brax).

## MuJoCo и Google Colab

Физика Go1 по умолчанию считается в **MuJoCo MJX** (`backend: mjx` в `scripts/configs/go1.yaml`). Алгоритм SSRL тот же: белая часть — матрица масс и силы смещения MuJoCo, чёрная часть — нейросеть. Прежний движок Brax включается так: `backend=generalized use_x64=true`.

Ноутбук MJX: [colab/go1_mujoco_colab.ipynb](colab/go1_mujoco_colab.ipynb). Ноутбук Brax: [colab/go1_brax_colab.ipynb](colab/go1_brax_colab.ipynb) (`backend=generalized`, `use_x64=true`, опыт `ssrl_colab_brax`). В Colab нужен GPU (T4). Репозиторий кладётся на диск как zip `MyDrive/SSRL/ssrl_repo.zip` (без `.venv`, `.git`, `outputs`) либо уже лежит в `/content/ssrl`. Ячейка полного прогона не завершается сама и держит обучение в отдельном процессе: краткий обрыв интернета его не останавливает. Параметры опыта — список `OVERRIDES` в ноутбуке; новое имя `STUDY` получает свой каталог `ckpt/<имя>`.

Проверка физики локально, из каталога `ssrl/ssrl`:

```sh
pip install "mujoco-mjx==$(python -c 'import mujoco; print(mujoco.__version__)')"
python scripts/go1_mjx_smoke.py
```

Обучение:

```sh
python scripts/go1_train.py algo=ssrl render_during_training=false wandb.log_ssrl=false
```

## Installation

First, if [conda](https://docs.anaconda.com/miniconda/miniconda-install/) / [mamba](https://mamba.readthedocs.io/en/latest/installation/mamba-installation.html) is not already installed, install one of them. mamba is recommended and can be installed with the following:

```sh
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh
```

Here we create a conda environment, install JAX for CUDA, and then install the package. If CUDA is not available, follow the CPU installation instructions [here](https://github.com/jax-ml/jax). Starting in the `ssrl/ssrl` directory:

```sh
conda env create -n ssrl --file environment.yml
conda activate ssrl
pip install -U "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install -e .
```

## Go1 Simulated Training

Note: configuration is found in `scripts/configs/go1.yaml`.
Note: Wandb logging can be turned on/off in the `wandb` section of `scripts/configs/go1.yaml`.

Train using SSRL with default settings:

```sh
python scripts/go1_train.py
```

Train using black-box models:

```sh
python scripts/go1_train.py ssrl_dynamics_fn=mbpo
```

Training with a single-step loss:

```sh
python scripts/go1_train.py ssrl.model_loss_horizon=1
```

Training can be rendered to [wandb](https://wandb.ai/) by setting `wandb.entity` to your organization, `wandb.log_ssrl` to `true` and `render_epoch_interval` to the number of epochs between renders:

```sh
python scripts/go1_train.py wandb.entity=<YOUR_ORG_HERE> wandb.log_ssrl=true render_epoch_interval=10
```

![SSRL Simulation](../media/sim.gif)

## Simulated RL Benchmarks

Run SSRL on a standard RL benchmark with the following command, replacing `<env_name_here>` with `ant2`, `hopper2`, or `walker2d2`:

```sh
python scripts/rl_benchmarks.py env=<env_name_here>
```
