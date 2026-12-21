## Sweep PPO ensemble vs Brax, single 4x32 MLP actor, activation fixed (4bthf0f5)
Created at: 2026-12-19 16:32:39
Est. runs: 6

> ID:   4bthf0f5

**Description**
- seed: 1, 2, 3
- env_params.parameters.env_name: hopper, halfcheetah

---

Git hash: 36a06c5
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/4bthf0f5
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/4bthf0f5" 1 --count 6 --gpu
