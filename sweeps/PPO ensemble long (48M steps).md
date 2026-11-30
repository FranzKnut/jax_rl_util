## Sweep PPO ensemble long (48M steps) (wv0ph0c1)
Created at: 2026-11-30 23:56:14
Est. runs: 20

> ID:   wv0ph0c1

**Description**
- seed: 1, 2
- env_params.parameters.env_name: hopper, halfcheetah, ant, humanoid, walker2d
- optimizer_params.parameters.learning_rate: 0.0003
- model_config.parameters.num_modules: 1, 5

---

Git hash: c924ed7
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/wv0ph0c1
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/wv0ph0c1" 20
