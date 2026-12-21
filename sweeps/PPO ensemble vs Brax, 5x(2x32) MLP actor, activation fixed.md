## Sweep PPO ensemble vs Brax, 5x(2x32) MLP actor, activation fixed (udwx09a3)
Created at: 2026-12-19 16:32:29
Est. runs: 6

> ID:   udwx09a3

**Description**
- seed: 1, 2, 3
- env_params.parameters.env_name: hopper, halfcheetah

---

Git hash: 36a06c5
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/udwx09a3
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/udwx09a3" 1 --count 6 --gpu
