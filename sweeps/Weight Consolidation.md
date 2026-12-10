## Sweep Weight Consolidation (80l0zj6o)
Created at: 2026-12-07 01:58:09
Est. runs: 90

> ID:   80l0zj6o

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, humanoid, walker2d
- optimizer_params.parameters.learning_rate: 0.0003
- model_config.parameters.model_name: bptt, lru, lrc
- model_config.parameters.num_modules: 5
- cons_config.parameters.cons_type: ewc, si, none

---

Git hash: 4efe8a6
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/80l0zj6o
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/80l0zj6o" 90 --gpu
