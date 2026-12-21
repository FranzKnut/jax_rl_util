## Sweep PPO ensemble POMDP, MLP actor and critic, activation fixed (g4lug8dw)
Created at: 2026-12-19 22:26:09
Est. runs: 24

> ID:   g4lug8dw

**Description**
- seed: 1, 2, 3, 4
- env_params.parameters.env_name: hopper, halfcheetah, ant
- env_params.parameters.obs_mask: positions, velocities

---

Git hash: 36a06c5
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/g4lug8dw
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/g4lug8dw" 24 --count 1 --gpu
