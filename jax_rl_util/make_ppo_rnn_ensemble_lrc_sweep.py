"""Make a wandb grid sweep that ablates the LRC backbone of the PPO ensemble.

In sweep wob4qa76 LRC barely learned, while it was the best ant model in 4xiirap5. Between
the two, the learning rate went from 1e-3 to 3e-4 and num_layers from 1 to 2. This sweep
crosses both on ant and halfcheetah, with the other settings of
`make_ppo_rnn_ensemble_sweep`.

    poetry run python jax_rl_util/make_ppo_rnn_ensemble_lrc_sweep.py --dry-run
    poetry run python jax_rl_util/make_ppo_rnn_ensemble_lrc_sweep.py
"""

import copy

from jax_rl_util.baselines.ppo_rnn_ensemble import PPOEnsembleParams
from jax_rl_util.make_ppo_rnn_ensemble_sweep import PARAMS as BASE_PARAMS
from jax_rl_util.make_ppo_rnn_ensemble_sweep import run_trial
from jax_rl_util.util.sweeping import create_sweep, is_trial_run, make_sweep_config

PARAMS = copy.deepcopy(BASE_PARAMS)
PARAMS["env_params"]["parameters"]["env_name"] = {"values": ["ant", "halfcheetah"]}
PARAMS["optimizer_params"]["parameters"]["learning_rate"] = {"values": [3e-4, 1e-3]}
PARAMS["model_config"]["parameters"]["model_name"] = {"value": "lrc"}
PARAMS["model_config"]["parameters"]["num_layers"] = {"values": [1, 2]}
PARAMS["model_config"]["parameters"]["num_modules"] = {"value": 1}


if __name__ == "__main__":
    if is_trial_run():
        run_trial()
    else:
        create_sweep(
            make_sweep_config(
                PARAMS,
                PPOEnsembleParams,
                program=__file__,
                metric="best_eval_reward",
                goal="maximize",
                name="PPO ensemble LRC ablation",
            ),
            PPOEnsembleParams(repo="tuwien_roboracer"),
        )
