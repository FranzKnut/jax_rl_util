## Sweep PPO ensemble MemoryChain, recall lengths 5 to 100 (3v9133xp)
Created at: 2026-12-19 22:45:49
Est. runs: 60

> ID:   3v9133xp

**Description**
- seed: 1, 2, 3
- env_params.parameters.step_kwargs.parameters.memory_length: 5, 10, 20, 50, 100
- model_config.parameters.model_name: mlp, bptt, lru, lrc

---

Git hash: ee9064c
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/3v9133xp
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/3v9133xp" 6 --count 10 --gpu
