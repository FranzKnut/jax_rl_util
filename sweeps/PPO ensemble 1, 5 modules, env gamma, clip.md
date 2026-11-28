## Sweep PPO ensemble 1, 5 modules, env gamma, clip (6ukqs5gx)
Created at: 2026-11-28 01:02:41
Est. runs: 60

> ID:   6ukqs5gx

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, humanoid, walker2d
- optimizer_params.parameters.learning_rate: 0.0003
- model_config.parameters.model_name: bptt, lru, lrc
- model_config.parameters.num_modules: 1, 5

---

Git hash: afa23fd
URL: https://wandb.ai/franzknut/ppo_rnn_ensemble/sweeps/6ukqs5gx
Launch: ./launch_batch_slurm.sh "wandb agent franzknut/ppo_rnn_ensemble/6ukqs5gx" 60
