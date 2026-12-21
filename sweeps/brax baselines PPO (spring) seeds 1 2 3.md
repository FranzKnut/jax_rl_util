## Sweep brax baselines PPO (spring) seeds 1 2 3 (9i0la8nl)
Created at: 2026-12-19 01:27:12
Est. runs: 6

> ID:   9i0la8nl

**Description**
- env_config.parameters.env_name: hopper, halfcheetah
- env_config.parameters.init_kwargs.parameters.backend: spring
- seed: 1, 2, 3

---

Git hash: db687b2
URL: https://wandb.ai/tuwien_roboracer/brax_baselines/sweeps/9i0la8nl
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/brax_baselines/9i0la8nl" 1 --count 30 --gpu
