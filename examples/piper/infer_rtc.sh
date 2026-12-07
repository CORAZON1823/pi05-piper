#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source examples/piper/env.sh
if [[ " $* " == *" --help "* ]]; then
  env -u PYTHONPATH .venv/bin/python examples/piper/execute_rtc.py --help
  exit 0
fi
source examples/piper/ros_env.sh
run_id=$(date +%Y%m%dT%H%M%S%N)
output="$PIPER_RUNS/rtc/$run_id"
mkdir -p "$output"
bridge_mode=()
if [[ " $* " == *" --execute "* ]]; then bridge_mode=(--execute); fi
"$PIPER_ROS_PYTHON" -u examples/piper/ros_rtc.py "${bridge_mode[@]}" --output "$output" > "$output/bridge.log" 2>&1 &
bridge_pid=$!
trap 'kill "$bridge_pid" 2>/dev/null || true; wait "$bridge_pid" 2>/dev/null || true' EXIT
ready=false
for attempt in {1..80}; do
  if ! kill -0 "$bridge_pid" 2>/dev/null; then cat "$output/bridge.log"; exit 1; fi
  if grep -q 'RTC bridge ready' "$output/bridge.log"; then ready=true; break; fi
  sleep .25
done
if [[ "$ready" != true ]]; then cat "$output/bridge.log"; exit 1; fi
env -u PYTHONPATH .venv/bin/python -u examples/piper/execute_rtc.py --output "$output" "$@" 2>&1 | tee "$output/inference.log"
