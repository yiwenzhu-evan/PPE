# PPE: Proximal Policy Exploration for Preference-Based RL

Official implementation of the paper (NeurIPS 2025 accepted):
"Improving Reward Models with Proximal Policy Exploration for Preference-Based Reinforcement Learning".

## Paper summary
This paper studies how preference buffer coverage affects reward model reliability in preference-based RL. It shows that reward models trained on static buffers generalize poorly to out-of-distribution trajectories, which can misguide policy updates. We propose Proximal Policy Exploration (PPE) with two components: (1) a proximal-policy extension method that explores policy-proximal but under-covered regions, and (2) a mixture distribution query method that balances in-distribution and OOD queries to maintain evaluation accuracy. Experiments on DMControl and MetaWorld benchmarks demonstrate improved feedback efficiency and policy performance, with ablations validating the roles of the two components.

## Figures

![Motivating example: coverage vs. reward model reliability](./images/fig_motivating_example.png)

![PPE overview: proximal-policy extension + mixture query](./images/fig_ppe_overview.png)

![Benchmark results on DMControl/MetaWorld](./images/fig_benchmark_results.png)

## Contents
- `train_PEBBLE.py`: PEBBLE baseline.
- `train_PEBBLE_semi_dataaug.py`: SURF baseline (semi-supervised reward learning).
- `train_QPA.py`: QPA baseline.
- `train_QPA_RUNE.py`: RUNE baseline (disagreement-driven exploration).
- `train_PEBBLE_explorestd_morse.py`: PPE on the PEBBLE backbone.
- `train_QPA_explorestd_morse.py`: PPE on the QPA backbone (main results).
- `config/`: Hydra configs for paper settings.

## Requirements
- Python 3.6
- [MuJoCo](http://mujoco.org/) 2.0

## Install
```
conda env create -f conda_env.yml
conda activate bpref
pip install -e .[docs,tests,extra]
pip install dm_control dmc2gym
pip install git+https://github.com/Farama-Foundation/Metaworld.git@04be337a12305e393c0caf0cbf5ec7755c7c8feb
pip install pybullet
```

Local forks `custom_dmcontrol/` and `custom_dmc2gym/` are ignored by default. If you want to use them, remove those entries from `.gitignore` and install:
```
cd custom_dmcontrol
pip install -e .
cd ../custom_dmc2gym
pip install -e .
cd ..
```

## Quick start (DMControl)
```
# PEBBLE
python train_PEBBLE.py env=walker_walk seed=1

# SURF
python train_PEBBLE_semi_dataaug.py env=walker_walk seed=1

# QPA
python train_QPA.py env=walker_walk seed=1

# RUNE (use disagreement-driven exploration agent)
python train_QPA_RUNE.py env=walker_walk seed=1 agent=sac_qpa_diruncertain

# PPE (QPA backbone, set MDQ + OOD sampling)
python train_QPA_explorestd_morse.py env=walker_walk seed=1 feed_type=8 mdq_rate=0.5
```

## MetaWorld example
```
# PEBBLE (Hammer)
python train_PEBBLE.py env=metaworld_hammer-v2 seed=1

# PPE on PEBBLE
python train_PEBBLE_explorestd_morse.py env=metaworld_hammer-v2 seed=1
```

## Paper configs
The scripts use fixed Hydra config files (note the `trian_*.yaml` filenames):
- `train_PEBBLE.py` -> `config/trian_PEBBLE.yaml`
- `train_PEBBLE_explorestd_morse.py` -> `config/trian_PEBBLE_morse.yaml`
- `train_PEBBLE_semi_dataaug.py` -> `config/train_PEBBLE_semi_dataaug.yaml`
- `train_QPA.py` -> `config/trian_QPA.yaml`
- `train_QPA_RUNE.py` -> `config/trian_QPA.yaml` (set `agent=sac_qpa_diruncertain`)
- `train_QPA_explorestd_morse.py` -> `config/trian_QPA_explore_morse.yaml`
- `train_QPA_RUNE.py` can use `agent=sac_qpa_diruncertain` via command-line.

## Notes
- Each script uses the default Hydra config referenced in the file header.
- You can override any hyperparameter via command-line, e.g. `reward_update=200`.
- Logs are written under `exp_*` directories defined in the configs.

## Citation
If you use this code, please cite:
```
@inproceedings{zhuimproving,
  title={Improving Reward Models with Proximal Policy Exploration for Preference-Based Reinforcement Learning},
  author={Zhu, Yiwen and Liu, Jinyi and Gu, Pengjie and Yuan, Yifu and Ge, Zhenxing and Wei, Wenya and Fang, Zhou and Hu, Yujing and An, Bo},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems}
}
```
