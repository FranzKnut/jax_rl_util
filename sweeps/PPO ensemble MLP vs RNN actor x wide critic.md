## Sweep PPO ensemble MLP vs RNN actor x wide critic (xz4qetgb)
Created at: 2026-12-11 00:10:00
Est. runs: 48

> ID:   xz4qetgb

**Description**
- seed: 1, 2
- scale_reward: False, True
- env_params.parameters.env_name: halfcheetah, hopper, walker2d
- optimizer_params.parameters.learning_rate: 0.0003
- model_config.parameters.model_name: bptt, mlp
- model_config.parameters.num_modules: 5
- separate_critic: False, True

---

Git hash: 126b319
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/xz4qetgb
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/xz4qetgb" 48 --gpu
