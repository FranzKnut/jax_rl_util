## Sweep PPO ensemble popjym Medium (av0a0nxg)
Created at: 2026-12-19 22:45:50
Est. runs: 156

> ID:   av0a0nxg

**Description**
- seed: 1, 2, 3
- env_params.parameters.env_name: AutoencodeMedium, BattleshipMedium, StatelessCartPoleMedium, NoisyStatelessCartPoleMedium, ConcentrationMedium, CountRecallMedium, HigherLowerMedium, MinesweeperMedium, MultiArmedBanditMedium, StatelessPendulumMedium, NoisyStatelessPendulumMedium, RepeatFirstMedium, RepeatPreviousMedium
- model_config.parameters.model_name: mlp, bptt, lru, lrc

---

Git hash: ee9064c
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/av0a0nxg
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/av0a0nxg" 13 --count 12 --gpu
