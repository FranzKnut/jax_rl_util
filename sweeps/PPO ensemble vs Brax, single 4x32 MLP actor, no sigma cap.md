## Sweep PPO ensemble vs Brax, single 4x32 MLP actor, no sigma cap (qeptpovo)
Created at: 2026-12-19 15:24:40
Est. runs: 6

> ID:   qeptpovo

**Description**
- seed: 1, 2, 3
- env_params.parameters.env_name: hopper, halfcheetah

---

Git hash: 57cf56b
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/qeptpovo
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/qeptpovo" 2 --count 3 --gpu
