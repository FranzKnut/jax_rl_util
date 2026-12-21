## Sweep PPO ensemble POMDP (positions or velocities only), Brax-like defaults (j21bmge3)
Created at: 2026-12-18 14:03:33
Est. runs: 64

> ID:   j21bmge3

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, walker2d
- env_params.parameters.obs_mask: positions, velocities
- model_config.parameters.model_name: mlp, bptt, lru, lrc

---

Git hash: 7a032b9
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/j21bmge3
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/j21bmge3" 8 --count 8 --gpu
