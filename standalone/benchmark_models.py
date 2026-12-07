"""Benchmark int8 TFLite FOMO models on the dataset (PC, bit-exact int8 inference).

    python standalone/benchmark_models.py --dataset dataset \
        --model "v1 (96px)=output_esp32/model_int8.tflite" \
        --model "v2 (160px)=output_esp32_v2/model_int8.tflite" --out benchmarks/pc_metrics.json

For each model: threshold chosen on the VALID split (best object F1), metrics reported on
the TEST split at that threshold and at 0.50, plus a full threshold sweep (PR curve).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fomo_lib as F  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="name=path/to/model_int8.tflite")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    args = ap.parse_args()

    valid = F.load_split(args.dataset, "valid")
    test = F.load_split(args.dataset, "test")
    results = {"dataset": str(args.dataset), "n_valid": len(valid), "n_test": len(test),
               "n_test_objects": int(sum(len(s.polygons) for s in test)), "models": {}}
    for spec in args.model:
        name, path = spec.split("=", 1)
        path = Path(path)
        m = F.Int8Model(path)
        print(f"== {name}: {path} input {m.size} grid {m.grid}", flush=True)
        xv, yv = F.load_arrays(valid, m.size, args.cache)
        xt, yt = F.load_arrays(test, m.size, args.cache)
        pv = m.probs(xv)
        t0 = time.perf_counter()
        pt = m.probs(xt)
        pc_ms = (time.perf_counter() - t0) / len(xt) * 1000
        sweep_v = F.sweep(pv, valid, yv)
        best = max(sweep_v, key=lambda r: r["object"]["f1"])
        thr = best["threshold"]
        r = {
            "path": str(path), "size_bytes": path.stat().st_size, "input": m.size, "grid": m.grid,
            "outputs_probabilities": m.is_prob, "pc_int8_ms_per_image": pc_ms,
            "best_threshold_valid": thr,
            "test_at_best": F.evaluate(pt, test, yt, thr),
            "test_at_0.50": F.evaluate(pt, test, yt, 0.5),
            "test_sweep": F.sweep(pt, test, yt),
            "valid_sweep": sweep_v,
        }
        results["models"][name] = r
        o = r["test_at_best"]["object"]
        print(f"   thr {thr:.2f}: object P {o['precision']:.3f} R {o['recall']:.3f} F1 {o['f1']:.3f}  "
              f"cell F1 {r['test_at_best']['cell']['f1']:.3f}  PC {pc_ms:.2f} ms/img", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
