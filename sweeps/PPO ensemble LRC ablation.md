## Sweep PPO ensemble LRC ablation (940al7yn)
Created at: 2026-11-30 23:56:02
Est. runs: 16

> ID:   940al7yn

**Description**
- seed: 1, 2
- env_params.parameters.env_name: ant, halfcheetah
- optimizer_params.parameters.learning_rate: 0.0003, 0.001
- model_config.parameters.num_layers: 1, 2

---

Git hash: c924ed7
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/940al7yn
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/940al7yn" 16
