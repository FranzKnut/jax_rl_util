## Sweep PPO ensemble POMDP, memory in actor or critic: BPTT, BPTT critic (cazlzs00)
Created at: 2026-12-19 22:38:27
Est. runs: 24

> ID:   cazlzs00

**Description**
- seed: 1, 2, 3, 4
- env_params.parameters.env_name: hopper, halfcheetah, ant
- env_params.parameters.obs_mask: positions, velocities

---

Git hash: ee9064c
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/cazlzs00
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/cazlzs00" 24 --count 1 --gpu
