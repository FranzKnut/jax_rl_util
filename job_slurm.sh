#!/bin/bash
# Generic SLURM job. Resources come from sbatch args in launch_batch_slurm.sh.
# JOB_SETUP (optional) is eval'd before the command for server-specific env.

#SBATCH -J "RTRRL"
#SBATCH --output=./slurm_out/%x-%j.out

echo
echo 'Hello from node: '$HOSTNAME
echo 'Number of nodes: '$SLURM_JOB_NUM_NODES
echo 'Tasks per node:  '$SLURM_TASKS_PER_NODE
echo 'Partition used:  '$SLURM_JOB_PARTITION
echo 'Using the nodes: '$SLURM_JOB_NODELIST
echo

if [ -n "$JOB_SETUP" ]; then
    echo "$JOB_SETUP"
    eval "$JOB_SETUP"
fi

echo "$@"
"$@"
