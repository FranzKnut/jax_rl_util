## Sweep Pre-check: halfcheetah LRU without and with layer norm (iznrgksa)
Created at: 2026-12-19 19:01:07
Est. runs: 8

> ID:   iznrgksa

**Description**
- seed: 3, 4, 5, 6
- model_config.parameters.layer_config.parameters.norm: None, layer

---

Git hash: 36a06c5
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/iznrgksa
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/iznrgksa" 8 --count 1 --gpu
