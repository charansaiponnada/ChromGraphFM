#!/bin/bash
# Open the sealed test split for the Evo2HiC comparisons only (after every Evo2HiC
# validation decision; see the note at the end of docs/preregistration_external_contact.md).
# Starts and resumes like run_external_compare.sh:  bash scripts/run_evo2hic_test.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=logs/external_compare
mkdir -p $LOG
if [ -z "${XT_INNER:-}" ]; then
  if tmux has-session -t xtest 2>/dev/null; then echo "already running: tmux attach -t xtest"; exit 0; fi
  tmux new-session -d -s xtest "XT_INNER=1 bash $0 2>&1 | tee -a $LOG/test_evo2hic.log"
  echo "started: tmux attach -t xtest"; exit 0
fi
step() {
  local name=$1; shift
  if [ -e $LOG/done.$name ]; then echo "$(date -Is) skip  $name (done)"; return 0; fi
  for attempt in 1 2 3; do
    echo "$(date -Is) start $name (attempt $attempt)"
    if "$@" >> $LOG/$name.log 2>&1; then touch $LOG/done.$name; echo "$(date -Is) done  $name"; return 0; fi
    echo "$(date -Is) FAIL  $name (attempt $attempt): see $LOG/$name.log"; sleep 30
  done
  return 1
}
FULL="full_seed1 full_seed2 full_seed3"
step test_embed_full $PY scripts/compare_models.py embed --models $FULL --splits test --device cuda:0
step test_contact_run_evo2hic $PY scripts/compare_models.py run --split test --open-test \
     --models $FULL evo2hic distance --device cuda:0
step test_contact_decide_evo2hic $PY scripts/compare_models.py decide --split test --open-test \
     --models $FULL evo2hic distance
step test_dec_gm_evo2hic    $PY scripts/window_probe.py decide --neutral-local --vs evo2hic --split test &
step test_dec_k562_evo2hic  $PY scripts/window_probe.py decide --neutral-local --vs evo2hic --tasks k562 --split test &
step test_dec_indep_evo2hic $PY scripts/window_probe.py decide --neutral-local --vs evo2hic --tasks indep --split test &
wait
echo "$(date -Is) ===== EVO2HIC TEST COMPLETE ====="
