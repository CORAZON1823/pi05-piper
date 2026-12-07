#!/usr/bin/env bash
# Source this before model/LeRobot commands. No robot IO.
export OPENPI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export HF_LEROBOT_HOME="${PIPER_DATA_HOME:-$OPENPI_ROOT/../glue-stick-handover-dataset/lerobot}"
unset LEROBOT_HOME
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/openpi}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export PIPER_RUNS="${PIPER_RUNS:-$OPENPI_ROOT/runs/piper}"
