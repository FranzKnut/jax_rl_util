## Sweep PPO ensemble vs Brax, 5x(2x32) MLP actor (wny9qbce)
Created at: 2026-12-19 01:27:12
Est. runs: 12

> ID:   wny9qbce

**Description**
- seed: 1, 2, 3
- env_params.parameters.env_name: hopper, halfcheetah
- obs_stats_update: after, before

---

Git hash: db687b2
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/wny9qbce
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/wny9qbce" 2 --count 6 --gpu
