#!/usr/bin/env bash
# Packages the results of ./run.sh into proof_of_execution.tar.gz for the
# Coursera "Proof of execution artifacts" upload.
#
# Included: the run log, per-image CSV timings, summaries and all saved
# before/after images. Use --no-images to include only text results.

set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -f output/run_log.txt ]]; then
  echo "output/run_log.txt not found - run ./run.sh first." >&2
  exit 1
fi

ARCHIVE=proof_of_execution.tar.gz
if [[ "${1:-}" == "--no-images" ]]; then
  tar -czf "$ARCHIVE" output/run_log.txt output/*/timings.csv \
    output/*/summary.txt
else
  tar -czf "$ARCHIVE" output
fi

# Small copy for the git repository: text results plus before/after images
# of the first three inputs of each run.
rm -rf results
for run_dir in output/*/; do
  name=$(basename "$run_dir")
  mkdir -p "results/$name"
  cp "$run_dir"/timings.csv "$run_dir"/summary.txt "results/$name/" \
    2>/dev/null || true
  cp "$run_dir"/00[0-2]_*_before.png "$run_dir"/00[0-2]_*_after_*.png \
    "results/$name/" 2>/dev/null || true
done
cp output/run_log.txt results/

echo "Created $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
echo "Refreshed results/ (commit this folder to the repository)"
echo "Contents:"
tar -tzf "$ARCHIVE" | head -n 40
