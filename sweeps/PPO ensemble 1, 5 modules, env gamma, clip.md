## Sweep PPO ensemble 1, 5 modules, env gamma, clip (rkszs5bs)
Created at: 2026-11-28 02:26:40
Est. runs: 60

> ID:   rkszs5bs

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, humanoid, walker2d
- optimizer_params.parameters.learning_rate: 0.0003
- model_config.parameters.model_name: bptt, lru, lrc
- model_config.parameters.num_modules: 1, 5

---

Git hash: c924ed7
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/rkszs5bs
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/rkszs5bs" 60
