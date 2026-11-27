## Sweep y (wob4qa76)
Created at: 2026-11-27 10:46:51
Est. runs: 60

> ID:   wob4qa76

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, humanoid, walker2d
- optimizer_params.parameters.learning_rate: 0.0003
- model_config.parameters.model_name: bptt, lru, lrc
- model_config.parameters.num_modules: 1, 5

---

Git hash: 385edfc
URL: https://wandb.ai/franzknut/ppo_rnn_ensemble/sweeps/wob4qa76
Launch: ./launch_batch_slurm.sh "wandb agent franzknut/ppo_rnn_ensemble/wob4qa76" 60
