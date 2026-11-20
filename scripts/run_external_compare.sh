#!/bin/bash
# The whole external-model comparison (docs/preregistration_external_contact.md),
# validation only. ONE command both starts and resumes it:
#
#     bash scripts/run_external_compare.sh        # starts tmux session "xcmp", or says it runs
#     tmux attach -t xcmp                         # watch;  log: logs/external_compare/run.log
#
# Every step is idempotent. Finished steps leave logs/external_compare/done.<step>
# and are skipped; an interrupted step resumes (Caduceus sample by sample, other
# embeddings model by model). A failing step is retried 3 times. If the Jupyter
# server is stopped (idle culler), everything dies with it: rerun this command.
#
# Order: Evo2HiC first (every Evo2HiC comparison in ~1 h), Caduceus in the
# background throughout (~3.6 h on both GPUs), then everything else.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=logs/external_compare
mkdir -p $LOG

if [ -z "${XCMP_INNER:-}" ]; then
  if tmux has-session -t xcmp 2>/dev/null; then echo "already running: tmux attach -t xcmp"; exit 0; fi
  tmux new-session -d -s xcmp "XCMP_INNER=1 bash $0 2>&1 | tee -a $LOG/run.log"
  echo "started: tmux attach -t xcmp   (log: $LOG/run.log)"
  exit 0
fi

step() {   # step <name> <command...>
  local name=$1; shift
  if [ -e $LOG/done.$name ]; then echo "$(date -Is) skip  $name (done)"; return 0; fi
  for attempt in 1 2 3; do
    echo "$(date -Is) start $name (attempt $attempt)"
    if "$@" >> $LOG/$name.log 2>&1; then
      touch $LOG/done.$name; echo "$(date -Is) done  $name"; return 0
    fi
    echo "$(date -Is) FAIL  $name (attempt $attempt): see $LOG/$name.log"; sleep 60
  done
  return 1
}
wp() { $PY scripts/window_probe.py "$@"; }
cmp() { $PY scripts/compare_models.py "$@"; }

echo "$(date -Is) ===== run (re)started, commit $(git rev-parse --short HEAD) ====="
FULL="full_seed1 full_seed2 full_seed3"
B0="b0_dna_only_seed1 b0_dna_only_seed2 b0_dna_only_seed3"

# Lane A, in the background: Caduceus on both GPUs (the long pole).
( step embed_caduceus cmp embed --models caduceus --caduceus-gpus 0 1 ) &
LANE_A=$!

# ---------------- Evo2HiC first ----------------
step embed_evo2hic cmp embed --models evo2hic distance --device cuda:1
step embed_full    cmp embed --models $FULL --splits train val --device cuda:1
step contact_run_evo2hic    cmp run    --models $FULL evo2hic distance --device cuda:1
step contact_decide_evo2hic cmp decide --models $FULL evo2hic distance

# DNA-only ChromGraphFM probes for K562 and the independent assays (none exist yet),
# one seed per job, spread over both GPUs; Evo2HiC's own probes alongside.
FITS=()
for s in 1 2 3; do
  g=$(( s % 2 ))
  ( step wp_full${s}_neutral_k562  wp fit --run full_seed$s --neutral-local --tasks k562  --device cuda:$g
    step wp_full${s}_neutral_indep wp fit --run full_seed$s --neutral-local --tasks indep --device cuda:$g ) &
  FITS+=($!)
done
step wp_evo2hic_all   wp fit --baseline evo2hic --tasks all   --device cuda:1
step dec_gm_evo2hic   wp decide --neutral-local --vs evo2hic &
EVO_DEC=($!)
step wp_evo2hic_indep wp fit --baseline evo2hic --tasks indep --device cuda:1
wait "${FITS[@]}"
step dec_k562_evo2hic  wp decide --neutral-local --vs evo2hic --tasks k562 &
EVO_DEC+=($!)
step dec_indep_evo2hic wp decide --neutral-local --vs evo2hic --tasks indep &
EVO_DEC+=($!)
wait "${EVO_DEC[@]}"
step best_evo2hic cmp best
echo "$(date -Is) ===== EVO2HIC COMPLETE: see $LOG/best_evo2hic.log ====="

# ---------------- everything else ----------------
step embed_local cmp embed --models $FULL $B0 evo2hic distance --device cuda:1
REST=()
for m in hyenadna hyenadna_ctx nt nt_ctx; do
  step dec_gm_$m   wp decide --neutral-local --vs $m &
  REST+=($!)
  step dec_k562_$m wp decide --neutral-local --vs $m --tasks k562 &
  REST+=($!)
done
wait "${REST[@]}"

echo "$(date -Is) waiting for Caduceus (lane A)"
wait $LANE_A
[ -e $LOG/done.embed_caduceus ] || { echo "Caduceus embedding failed 3 times; rerun to resume"; exit 1; }

step wp_caduceus_all   wp fit --baseline caduceus --tasks all   --device cuda:1
step wp_caduceus_indep wp fit --baseline caduceus --tasks indep --device cuda:1
CAD=()
step dec_gm_caduceus    wp decide --neutral-local --vs caduceus & CAD+=($!)
step dec_k562_caduceus  wp decide --neutral-local --vs caduceus --tasks k562 & CAD+=($!)
step dec_indep_caduceus wp decide --neutral-local --vs caduceus --tasks indep & CAD+=($!)
step contact_run    cmp run --device cuda:1
step contact_decide cmp decide
wait "${CAD[@]}"

missing=$(ls $LOG/*.log | sed 's#.*/##; s#\.log$##' | grep -v '^run$' | while read n; do [ -e $LOG/done.$n ] || echo $n; done)
if [ -n "$missing" ]; then echo "$(date -Is) NOT finished: $missing  (rerun to resume)"; exit 1; fi
step best cmp best
echo "$(date -Is) ===== ALL DONE: results/external_compare/best_val.json ====="
cat $LOG/best.log
