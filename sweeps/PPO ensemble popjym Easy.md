## Sweep PPO ensemble popjym Easy (ubzgr0j7)
Created at: 2026-12-19 22:45:49
Est. runs: 156

> ID:   ubzgr0j7

**Description**
- seed: 1, 2, 3
- env_params.parameters.env_name: AutoencodeEasy, BattleshipEasy, StatelessCartPoleEasy, NoisyStatelessCartPoleEasy, ConcentrationEasy, CountRecallEasy, HigherLowerEasy, MinesweeperEasy, MultiArmedBanditEasy, StatelessPendulumEasy, NoisyStatelessPendulumEasy, RepeatFirstEasy, RepeatPreviousEasy
- model_config.parameters.model_name: mlp, bptt, lru, lrc

---

Git hash: ee9064c
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/ubzgr0j7
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/ubzgr0j7" 13 --count 12 --gpu
