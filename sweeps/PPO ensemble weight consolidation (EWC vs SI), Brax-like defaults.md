## Sweep PPO ensemble weight consolidation (EWC vs SI), Brax-like defaults (azevdw9v)
Created at: 2026-12-20 22:24:53
Est. runs: 48

> ID:   azevdw9v

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, walker2d
- model_config.parameters.model_name: bptt, lru, lrc
- cons_config.parameters.cons_type: ewc, si

---

Git hash: 1083970
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/azevdw9v
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/azevdw9v" 49 --count 1 --gpu
