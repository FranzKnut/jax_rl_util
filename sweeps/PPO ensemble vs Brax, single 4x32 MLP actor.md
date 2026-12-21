## Sweep PPO ensemble vs Brax, single 4x32 MLP actor (ibvmsjwk)
Created at: 2026-12-19 01:27:12
Est. runs: 12

> ID:   ibvmsjwk

**Description**
- seed: 1, 2, 3
- env_params.parameters.env_name: hopper, halfcheetah
- obs_stats_update: after, before

---

Git hash: db687b2
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/ibvmsjwk
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/ibvmsjwk" 2 --count 6 --gpu
