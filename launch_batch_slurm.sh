#!/usr/bin/env bash
# Launch SLURM jobs running `python -m <command>` on a SLURM server.
#
#   ./launch_batch_slurm.sh [--no-prep] [--gpu] [--server vsc5|datalab] <command> [jobs_per_server]
#
# --no-prep skips the git pull / poetry update step on the servers.
# --gpu submits to the server's GPU partition.
# --server picks the SLURM server (default: datalab).
#
# All server-specific settings (env activation, sbatch args, job setup) live in
# the SERVER SPECIFIC CONFIGURATION block below; job_slurm.sh is generic.

repo_root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
repo_dir=$(basename "$repo_root")
repo_url=$(git -C "$repo_root" remote get-url origin 2>/dev/null)
usage="usage: ./launch_batch_slurm.sh [--no-prep] [--gpu] [--server vsc5|datalab] <command> [jobs_per_server]"

skip_prep=0
use_gpu=0
server="datalab"
args=()
while (( $# )); do
    case "$1" in
        --no-prep) skip_prep=1 ;;
        --gpu) use_gpu=1 ;;
        --server) server=${2:?$usage}; shift ;;
        --server=*) server=${1#--server=} ;;
        *) args+=("$1") ;;
    esac
    shift
done
set -- "${args[@]}"

### SERVER SPECIFIC CONFIGURATION
# activate:    shell snippet that activates the env for install/prep
# job_setup:   shell snippet eval'd inside job_slurm.sh before the command
# sbatch_args: sbatch args used for every job on this server
# cpu_args / gpu_args: appended depending on --gpu
case "$server" in
    datalab)
        servers=("datalab")
        # micromamba, not mamba: the alias isn't expanded in non-interactive bash
        activate="source ~/.bashrc && micromamba activate jax"
        # NVCC needs a writable tmp dir with enough space
        job_setup="export TMPDIR=/scratch/tmp && mkdir -p \$TMPDIR && source ~/.bashrc && micromamba activate jax"
        sbatch_args="--mem=200GB"
        cpu_args="--partition=CPU-amd"
        gpu_args="--gpus=1"
        ;;
    vsc5)
        servers=("vsc5")
        activate="echo"
        job_setup=""
        sbatch_args="--time=3:00:00"
        cpu_args="--partition=zen3_0512 --qos=zen3_0512 --ntasks=10 --mem=32G"
        gpu_args="--partition=zen2_0256_a40x2 --qos=zen2_0256_a40x2 --gres=gpu:1"
        ;;
    *)
        echo "Unknown server: $server (expected vsc5 or datalab)"
        exit 1
        ;;
esac
### END SERVER SPECIFIC CONFIGURATION

if (( use_gpu )); then
    sbatch_args="$sbatch_args $gpu_args"
else
    sbatch_args="$sbatch_args $cpu_args"
    # CPU nodes: skip the CUDA plugin, which breaks when it doesn't match the jax version
    job_setup="${job_setup:+$job_setup && }export JAX_PLATFORMS=cpu"
fi

slurm_out_dir="slurm_out"
install="git clone ${repo_url:?no git remote 'origin' found} $repo_dir && cd $repo_dir && $activate && poetry update"
prep="git pull && { $activate && poetry update; }"

cmd=${1:?$usage}
num_tasks=${2:-1}

launch="job_slurm.sh poetry run python -m $cmd"
run_id=$(date +%Y%m%d_%H%M%S)

servers_list=""
for server in "${servers[@]}"; do
    servers_list+="$server, "
done
servers_list=${servers_list%, }

ssh "$server" "env ${remote_env_str}bash -s" <<'EOF'
squeue -u $USER
EOF

echo "Command:      $cmd"
echo "sbatch args:  $sbatch_args"
(( skip_prep )) && echo "Skipping prep"
read -r -p "Launch $num_tasks agents on: $servers_list? (y/n) " answer
if [[ ! $answer == "y" ]]; then
    exit 0
fi

remote_env=(
    REPO_DIR="$repo_dir"
    RUN_ID="$run_id"
    NUM_TASKS="$num_tasks"
    INSTALL="$install"
    PREP="$prep"
    SLURM_OUT_DIR="$slurm_out_dir"
    SKIP_PREP="$skip_prep"
    SBATCH_ARGS="$sbatch_args"
    JOB_SETUP="$job_setup"
    LAUNCH="$launch"
    SWEEP_ID="$cmd"
)
# %q escapes each assignment so it survives the remote shell
remote_env_str=$(printf '%q ' "${remote_env[@]}")

for server in "${servers[@]}"; do
    echo

    ssh "$server" "env ${remote_env_str}bash -s" <<'EOF'
# set -euo pipefail
export PATH="~/.local/bin:$PATH"

if [ ! -d "$REPO_DIR/.git" ]; then
    echo
    echo $INSTALL
    eval "$INSTALL" || { echo "Install failed, aborting."; exit 1; }
fi

cd "$REPO_DIR" || exit 1
# SLURM silently drops logs if the output dir is missing
mkdir -p "$SLURM_OUT_DIR"
echo
echo "Current directory: $(pwd)"
if [ "$SKIP_PREP" = 1 ]; then
    echo "Skipping prep"
else
    echo $PREP
    eval "$PREP" || { echo "Prep failed, aborting."; exit 1; }
fi

# JOB_SETUP reaches job_slurm.sh via sbatch's default --export=ALL
for i in $(seq 1 "$NUM_TASKS"); do
    echo
    echo "Launching agent $i"
    session_name="${REPO_DIR}_${SWEEP_ID##*/}_${RUN_ID}_${i}"
    echo sbatch --job-name="$session_name" --output=$SLURM_OUT_DIR/slurm-%x_%j.out $SBATCH_ARGS $LAUNCH
    sbatch --job-name="$session_name" --output=$SLURM_OUT_DIR/slurm-%x_%j.out $SBATCH_ARGS $LAUNCH
done

echo
squeue -u $USER
EOF
    (( $? == 0 )) || { echo "Aborting: setup failed on $server"; exit 1; }
done
