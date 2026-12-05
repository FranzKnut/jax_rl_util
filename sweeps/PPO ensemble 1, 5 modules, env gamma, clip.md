## Sweep PPO ensemble 1, 5 modules, env gamma, clip (mfvpmj0i)
Created at: 2026-12-05 17:33:01
Est. runs: 60

> ID:   mfvpmj0i

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, humanoid, walker2d
- optimizer_params.parameters.learning_rate: 0.0003
- model_config.parameters.model_name: bptt, lru, lrc
- model_config.parameters.num_modules: 1, 5

---

Git hash: 3b0e6b7
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/mfvpmj0i
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/mfvpmj0i" 60 --gpu
