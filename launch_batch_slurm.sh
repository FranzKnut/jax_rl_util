#!/usr/bin/env bash
# Launch jobs running `python -m <command>` on a SLURM server or a plain server via tmux.
#
#   ./launch_batch_slurm.sh [--no-prep] [--gpu] [--count N] [--server vsc5|datalab|t400|t400-2] <command> [jobs_per_server]
#
# --no-prep skips the git pull / poetry update step on the servers.
# --count N lets each `wandb agent` job run N trials before exiting (wandb's --count).
# --gpu submits to the server's GPU partition (SLURM) or leaves the GPU visible (tmux).
# --server picks the server (default: datalab).
#
# All server-specific settings (scheduler, env activation, sbatch args, job setup)
# live in the SERVER SPECIFIC CONFIGURATION block below; job_slurm.sh is generic.

repo_root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
repo_dir=$(basename "$repo_root")
repo_url=$(git -C "$repo_root" remote get-url origin 2>/dev/null)
usage="usage: ./launch_batch_slurm.sh [--no-prep] [--gpu] [--count N] [--server vsc5|datalab|t400|t400-2] <command> [jobs_per_server]"

skip_prep=0
use_gpu=0
count=""
server="datalab"
args=()
while (( $# )); do
    case "$1" in
        --no-prep) skip_prep=1 ;;
        --gpu) use_gpu=1 ;;
        --count) count=${2:?$usage}; shift ;;
        --count=*) count=${1#--count=} ;;
        --server) server=${2:?$usage}; shift ;;
        --server=*) server=${1#--server=} ;;
        -*) echo "Unknown option: $1"; echo "$usage"; exit 1 ;;
        *) args+=("$1") ;;
    esac
    shift
done
set -- "${args[@]}"

### SERVER SPECIFIC CONFIGURATION
# scheduler:   slurm (sbatch job_slurm.sh) or tmux (detached session per job)
# activate:    shell snippet that activates the env for install/prep
# job_setup:   shell snippet run before the command
# sbatch_args: sbatch args used for every job on this server (slurm only)
# cpu_args / gpu_args: appended depending on --gpu (slurm only)
case "$server" in
    datalab)
        servers=("datalab")
        scheduler="slurm"
        # micromamba, not mamba: the alias isn't expanded in non-interactive bash
        activate="source ~/.bashrc && micromamba activate jax"
        # NVCC needs a writable tmp dir with enough space
        job_setup="export TMPDIR=/scratch/tmp && mkdir -p \$TMPDIR && source ~/.bashrc && micromamba activate jax"
        sbatch_args="--mem=200GB"
        # Partition maxima; create_sweep's runs_per_agent must fit in them
        cpu_args="--partition=CPU-amd --time=6:00:00"
        gpu_args="--gpus=1 --time=24:00:00"
        ;;
    vsc5)
        servers=("vsc5")
        scheduler="slurm"
        activate="echo"
        job_setup=""
        sbatch_args="--time=10:00:00"
        cpu_args="--partition=zen3_0512 --qos=zen3_0512 --ntasks=10 --mem=32G"
        gpu_args="--partition=zen2_0256_a40x2 --qos=zen2_0256_a40x2 --gres=gpu:1"
        ;;
    t400|t400-2)
        servers=("$server")
        scheduler="tmux"
        activate="echo"
        job_setup=""
        ;;
    *)
        echo "Unknown server: $server (expected vsc5, datalab, t400 or t400-2)"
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

# Headless MuJoCo rendering (e.g. brax videos): mujoco reads MUJOCO_GL once at import,
# so pick a backend before python starts. Each candidate is tried in a throwaway process,
# since a broken EGL crashes mujoco's import. If none works, MUJOCO_GL stays unset and
# the job still runs; brax_baselines then skips the video.
gl_probe='if [ -z "${MUJOCO_GL:-}" ] && [ -z "${DISPLAY:-}" ]; then for gl in egl osmesa; do if MUJOCO_GL=$gl poetry run python -c "import mujoco; mujoco.GLContext(8, 8).make_current()" >/dev/null 2>&1; then export MUJOCO_GL=$gl; break; fi; done; fi; echo "MUJOCO_GL=${MUJOCO_GL:-unset}"'
job_setup="${job_setup:+$job_setup && }{ $gl_probe; }"

case "$scheduler" in
    slurm) out_dir="slurm_out"; status_cmd='squeue -u $USER' ;;
    tmux) out_dir="logs/launch"; status_cmd='tmux ls 2>/dev/null || echo "No tmux sessions"' ;;
esac
install="git clone ${repo_url:?no git remote 'origin' found} $repo_dir && cd $repo_dir && $activate && poetry update"
prep="git pull && { $activate && poetry update; }"

cmd=${1:?$usage}
num_tasks=${2:-1}

if [[ -n $count ]]; then
    [[ $count =~ ^[1-9][0-9]*$ ]] || { echo "--count must be a positive integer, got: $count"; exit 1; }
    [[ $cmd == "wandb agent "* ]] || { echo "--count only applies to 'wandb agent' commands"; exit 1; }
    cmd="wandb agent --count $count ${cmd#wandb agent }"
fi

launch="poetry run python -m $cmd"
[[ $scheduler == slurm ]] && launch="job_slurm.sh $launch"
run_id=$(date +%Y%m%d_%H%M%S)

servers_list=""
for s in "${servers[@]}"; do
    servers_list+="$s, "
done
servers_list=${servers_list%, }

for s in "${servers[@]}"; do
    echo "== $s"
    ssh "$s" "bash -s" <<<"$status_cmd"
done

echo "Command:      $cmd"
echo "Scheduler:    $scheduler"
[[ $scheduler == slurm ]] && echo "sbatch args:  $sbatch_args"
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
    OUT_DIR="$out_dir"
    SKIP_PREP="$skip_prep"
    SCHEDULER="$scheduler"
    SBATCH_ARGS="$sbatch_args"
    JOB_SETUP="$job_setup"
    LAUNCH="$launch"
    SWEEP_ID="$cmd"
    STATUS_CMD="$status_cmd"
)
# %q escapes each assignment so it survives the remote shell
remote_env_str=$(printf '%q ' "${remote_env[@]}")

for s in "${servers[@]}"; do
    echo

    ssh "$s" "env ${remote_env_str}bash -s" <<'EOF'
# set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

if [ ! -d "$REPO_DIR/.git" ]; then
    echo
    echo $INSTALL
    eval "$INSTALL" || { echo "Install failed, aborting."; exit 1; }
fi

cd "$REPO_DIR" || exit 1
# SLURM silently drops logs if the output dir is missing
mkdir -p "$OUT_DIR"
echo
echo "Current directory: $(pwd)"
if [ "$SKIP_PREP" = 1 ]; then
    echo "Skipping prep"
else
    echo $PREP
    eval "$PREP" || { echo "Prep failed, aborting."; exit 1; }
fi

for i in $(seq 1 "$NUM_TASKS"); do
    echo
    echo "Launching agent $i"
    session_name="${REPO_DIR}_${SWEEP_ID##*/}_${RUN_ID}_${i}"
    # tmux rejects '.' and ':' in session names
    session_name=${session_name//[.:]/_}
    if [ "$SCHEDULER" = slurm ]; then
        # JOB_SETUP reaches job_slurm.sh via sbatch's default --export=ALL
        echo sbatch --job-name="$session_name" --output=$OUT_DIR/slurm-%x_%j.out $SBATCH_ARGS $LAUNCH
        sbatch --job-name="$session_name" --output=$OUT_DIR/slurm-%x_%j.out $SBATCH_ARGS $LAUNCH
    else
        log="$PWD/$OUT_DIR/$session_name.log"
        # tmux sessions don't inherit this shell's env, so inline everything
        job="export PATH=\"$PATH\"; ${JOB_SETUP:+$JOB_SETUP && }$LAUNCH"
        job_cmd=$(printf '{ %s; } 2>&1 | tee -a %q' "$job" "$log")
        echo tmux new-session -d -s "$session_name" -c "$PWD" "$job_cmd"
        tmux new-session -d -s "$session_name" -c "$PWD" bash -lc "$job_cmd"
    fi
done

echo
eval "$STATUS_CMD"
EOF
    (( $? == 0 )) || { echo "Aborting: setup failed on $s"; exit 1; }
done
