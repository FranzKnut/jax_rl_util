## Sweep PPO ensemble, Brax-like defaults, activation fixed (nol5lbp2)
Created at: 2026-12-19 17:48:40
Est. runs: 40

> ID:   nol5lbp2

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, humanoid, walker2d
- model_config.parameters.model_name: mlp, bptt, lru, lrc

---

Git hash: 36a06c5
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/nol5lbp2
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/nol5lbp2" 40 --count 1 --gpu
