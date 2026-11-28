## Sweep PPO ensemble LRC ablation (3hwyvmva)
Created at: 2026-11-28 01:03:20
Est. runs: 16

> ID:   3hwyvmva

**Description**
- seed: 1, 2
- env_params.parameters.env_name: ant, halfcheetah
- optimizer_params.parameters.learning_rate: 0.0003, 0.001
- model_config.parameters.num_layers: 1, 2

---

Git hash: 36bb89c
URL: https://wandb.ai/franzknut/ppo_rnn_ensemble/sweeps/3hwyvmva
Launch: ./launch_batch_slurm.sh "wandb agent franzknut/ppo_rnn_ensemble/3hwyvmva" 16
