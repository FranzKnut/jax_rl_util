## Sweep PPO ensemble popjym Hard (81hlykhp)
Created at: 2026-12-19 22:45:51
Est. runs: 156

> ID:   81hlykhp

**Description**
- seed: 1, 2, 3
- env_params.parameters.env_name: AutoencodeHard, BattleshipHard, StatelessCartPoleHard, NoisyStatelessCartPoleHard, ConcentrationHard, CountRecallHard, HigherLowerHard, MinesweeperHard, MultiArmedBanditHard, StatelessPendulumHard, NoisyStatelessPendulumHard, RepeatFirstHard, RepeatPreviousHard
- model_config.parameters.model_name: mlp, bptt, lru, lrc

---

Git hash: ee9064c
URL: https://wandb.ai/tuwien_roboracer/ppo_rnn_ensemble/sweeps/81hlykhp
Launch: ./launch_batch_slurm.sh "wandb agent tuwien_roboracer/ppo_rnn_ensemble/81hlykhp" 13 --count 12 --gpu
