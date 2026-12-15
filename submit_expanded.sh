#!/usr/bin/env bash
# Submit the four study stages to Slurm. Each stage waits for the previous one.
set -euo pipefail

# Slurm runs a copy of this file. The job starts in the repository via --chdir.
if [[ ${1:-} == --worker ]]; then
    stage=$2
    python_bin=$3
    shift 3
    export MPLBACKEND=Agg JAX_PLATFORMS=cpu
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    args=("$stage")
    case "$stage" in
        train|test) args+=(--index "${SLURM_ARRAY_TASK_ID:?Expected a Slurm array index}") ;;
        select|collect) ;;
        *) echo "Unknown stage: $stage" >&2; exit 2 ;;
    esac
    exec "$python_bin" -u -m viscoelastic.expanded "${args[@]}" "$@"
fi

usage() {
    echo "Usage: bash submit_expanded.sh [--smoke] [--dry-run]"
    echo "       [--max-epochs N] [--min-epochs N] [--check-every N] [--patience N] [--min-delta X]"
}

dry_run=0
indices=0-4
name=expanded
options=()
while (( $# )); do
    case "$1" in
        --smoke) indices=0-1; name=expanded-smoke; options+=(--smoke) ;;
        --dry-run) dry_run=1 ;;
        --help|-h) usage; exit 0 ;;
        --max-epochs|--min-epochs|--check-every|--patience|--min-delta)
            if (( $# < 2 )) || [[ -z $2 || $2 == --* ]]; then
                echo "Missing value for $1" >&2; exit 2
            fi
            options+=("$1" "$2")
            shift ;;
        --max-epochs=*|--min-epochs=*|--check-every=*|--patience=*|--min-delta=*)
            options+=("$1") ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

cd "$(dirname "$0")"
root=$(pwd -P)
run=${RUN_DIR:-"$root/runs/$name"}
if [[ $run != /* ]]; then run="$root/$run"; fi
options+=(--run "$run")

python_bin=${PYTHON:-python}
if [[ -z ${PYTHON:-} ]] && ! command -v python >/dev/null; then python_bin=python3; fi
if (( ! dry_run )); then
    python_bin=$(command -v "$python_bin") || { echo "Set PYTHON to your Python executable." >&2; exit 1; }
    mkdir -p "$run/logs"
fi

# Leave site settings to Slurm unless the user specifies them.
partition=${SBATCH_PARTITION:-${PARTITION:-}}
account=${SBATCH_ACCOUNT:-${ACCOUNT:-}}
qos=${SBATCH_QOS:-${QOS:-}}
common=(sbatch --parsable --chdir="$root" --nodes=1 --ntasks=1 --export=ALL
        --cpus-per-task="${SBATCH_CPUS_PER_TASK:-${CPUS_PER_TASK:-2}}"
        --mem="${SBATCH_MEM_PER_NODE:-${MEMORY:-8G}}")
if [[ -n $partition ]]; then common+=(--partition="$partition"); fi
if [[ -n $account ]]; then common+=(--account="$account"); fi
if [[ -n $qos ]]; then common+=(--qos="$qos"); fi

previous=
submit_stage() {
    local stage=$1 wall=$2 log_id=%j reply
    local cmd=("${common[@]}" --job-name="ve-$stage" --time="$wall")
    if [[ -n $previous ]]; then cmd+=(--dependency="afterok:$previous"); fi
    if [[ $stage == train || $stage == test ]]; then
        cmd+=(--array="$indices")
        log_id=%A_%a
    fi
    cmd+=(--output="$run/logs/$stage-$log_id.log" "$root/submit_expanded.sh"
          --worker "$stage" "$python_bin" "${options[@]}")
    if (( dry_run )); then
        printf '%q ' "${cmd[@]}"
        printf '\n'
        previous="${stage}_job_id"
    else
        reply=$("${cmd[@]}")
        # Slurm can append the cluster name after a semicolon.
        previous=${reply%%;*}
        if [[ ! $previous =~ ^[0-9]+$ ]]; then
            echo "Unexpected sbatch response for $stage: $reply" >&2; exit 1
        fi
        printf '%s job %s\n' "$stage" "$previous"
    fi
}

submit_stage train "${TRAIN_TIME:-04:00:00}"
submit_stage select "${SELECT_TIME:-00:15:00}"
submit_stage test "${TEST_TIME:-02:00:00}"
submit_stage collect "${COLLECT_TIME:-00:15:00}"
printf 'Logs %s/logs\nResults %s/expanded_results.zip\n' "$run" "$run"
