"""ChromGraphFM vs Caduceus vs Evo2HiC (and HyenaDNA / NT-v2) on real data, every task.

Protocol, fixed before any number: docs/preregistration_external_contact.md.
Real GM12878 shards and real released weights only. A missing checkpoint or
shard is an error; nothing is ever synthesised or randomly initialised.

    # 0. cost, measured on 8 real val samples per model
    python scripts/compare_models.py bench

    # 1. embeddings (DNA in, vectors out; reads no label) for train / val / test
    python scripts/compare_models.py embed --device cuda:0

    # 2. contact task: probe every model on val, then the pre-registered decision
    python scripts/compare_models.py run
    python scripts/compare_models.py decide

    # 3. per-window tasks (scripts/window_probe.py reads the same embeddings)
    python scripts/window_probe.py fit --baseline caduceus --tasks all
    python scripts/window_probe.py decide --neutral-local --vs caduceus   # etc.

    # 4. "best": the tasks on which Full beats every external model
    python scripts/compare_models.py best

    # 5. once, after every val decision: the sealed test split
    python scripts/compare_models.py run --split test --open-test

Models: run names under results/ (ChromGraphFM checkpoints), plus `caduceus`,
`evo2hic` and `distance` (separation-only floor, real pairs). Default:
full_seed1-3, b0_dna_only_seed1-3 (reference), caduceus, evo2hic, distance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chromgraph import compare  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("bench", "embed", "run", "decide", "best"))
    ap.add_argument("--models", nargs="+", default=list(compare.DEFAULT_MODELS))
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    help="embed: which splits (embedding reads DNA only)")
    ap.add_argument("--open-test", action="store_true",
                    help="required to score --split test; only after the val decisions")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--bench-samples", type=int, default=8)
    ap.add_argument("--caduceus-gpus", nargs="+", default=None, metavar="GPU",
                    help="shard Caduceus over these GPUs, e.g. 0 1 (no number changes)")
    args = ap.parse_args(argv)
    if args.caduceus_gpus:
        import os
        os.environ["CADUCEUS_GPUS"] = ",".join(args.caduceus_gpus)

    if args.split == "test" and not args.open_test and args.mode in ("run", "decide", "best"):
        ap.error("the test split is sealed; add --open-test (once, after the val decisions)")

    if args.mode == "bench":
        res = compare.bench(tuple(args.models), args.bench_samples, args.device, args.batch_size)
        print(json.dumps(res, indent=2))
        n = sum(res["split_samples"].values())
        print(f"\nper model, embedding all {n} real samples (train+val+test) on one GPU:")
        for m, s in sorted(res["seconds_per_sample"].items(), key=lambda kv: -kv[1]):
            print(f"  {m:22s} {s:7.3f} s/sample  ->  {s * n / 60:7.1f} min")
        total = sum(res["seconds_per_sample"].values()) * n
        print(f"  {'total':22s} {'':17s}  {total / 60:7.1f} min "
              f"(+ {res['probe_fit_seconds_each'] * len(args.models) / 60:.1f} min of probe fits)")
        return 0
    if args.mode == "embed":
        compare.embed_splits(tuple(args.models), tuple(args.splits), args.device, args.batch_size)
        return 0
    if args.mode == "run":
        compare.run(tuple(args.models), args.split, args.device, args.open_test, args.batch_size)
        print(f"\nwritten: {compare.OUT}/summary_{args.split}.md")
        return 0
    if args.mode == "best":
        out = compare.best_across_tasks(args.split)
        for task, r in out["tasks"].items():
            print(f"{task:20s} {r['status']:10s} beats {r['beats']}"
                  + (f"  not {r['does_not_beat']}" if r["does_not_beat"] else "")
                  + (f"  missing {r['missing']}" if r["missing"] else ""))
        print(f"\nChromGraphFM is best on: {out['best_on'] or 'no task'}")
        return 0

    out = compare.decide(args.split, tuple(args.models))
    for name, c in out["primary"]["comparisons"].items():
        print(f"{name:24s} {c['diff']:+.4f}  CI{c['ci_level']:.1%} [{c['ci'][0]:+.4f}, "
              f"{c['ci'][1]:+.4f}]  {c['seeds_ahead']}  {c['verdict']}")
    print(f"\nwritten: {compare.OUT}/decision_{args.split}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
