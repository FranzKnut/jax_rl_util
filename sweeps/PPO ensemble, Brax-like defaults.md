## Sweep PPO ensemble, Brax-like defaults (a2oc1h57)
Created at: 2026-12-18 13:47:06
Est. runs: 40

> ID:   a2oc1h57

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, humanoid, walker2d
- model_config.parameters.model_name: mlp, bptt, lru, lrc

---

Git hash: df7e19b
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/a2oc1h57
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/a2oc1h57" 40 --count 1 --gpu
