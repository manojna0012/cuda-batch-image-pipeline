#!/usr/bin/env bash
# Builds the project and runs three demonstrations. Everything printed is
# also saved to output/run_log.txt so it can be used as proof of execution.
#
# Usage: ./run.sh            (uses images found under data/)
#        ./run.sh --quick    (smaller stress test, for a fast check)

set -uo pipefail
cd "$(dirname "$0")"

STRESS_COUNT=12
STRESS_SIZE=4096
if [[ "${1:-}" == "--quick" ]]; then
  STRESS_COUNT=3
  STRESS_SIZE=1024
fi

make build || { echo "Build failed"; exit 1; }

mkdir -p output
LOG=output/run_log.txt
: > "$LOG"
STATUS=0

run_step() {
  echo "\$ $*" | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
  local code=${PIPESTATUS[0]}
  echo "(exit code $code)" | tee -a "$LOG"
  echo | tee -a "$LOG"
  if [[ $code -ne 0 ]]; then STATUS=$code; fi
}

{
  echo "Run started: $(date)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv \
    2>/dev/null || echo "nvidia-smi not available"
  nvcc --version | tail -n 2
  echo
} | tee -a "$LOG"

# 1) Edge detection: Gaussian blur (custom kernel) + Sobel on every image.
run_step ./bin/gpu_pipeline.exe --input data --output output/edges \
  --ops blur,sobel --sigma 1.5

# 2) Contrast enhancement: histogram equalization, saving every stage.
run_step ./bin/gpu_pipeline.exe --input data --output output/enhance \
  --ops equalize --save-steps

# 3) Large-data stress test: big synthetic images through the full chain,
#    including the NPP library box filter. Only the first image is saved.
run_step ./bin/gpu_pipeline.exe --input none --output output/stress \
  --synthetic "$STRESS_COUNT" --synthetic-size "$STRESS_SIZE" \
  --ops blur,box,sobel,equalize --box-size 7 --max-saved 1

echo "Run finished: $(date)" | tee -a "$LOG"
echo "Results are in output/ (log: $LOG)"
exit $STATUS
