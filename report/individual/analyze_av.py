"""Supplementary tuning evidence; never edits the runner's result artifacts.

Run from the repository root: .venv/Scripts/python report/individual/analyze_av.py
Requires completed D --final and run_lab.py diagnose (normal).
"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "av")]
from av_lab import experiments, solution  # noqa: E402
from av_lab.tracker import Config, Tracker, scans  # noqa: E402


def main():
    branch = ROOT / "src" / "av"
    res = json.loads((branch / "results.json").read_text(encoding="utf-8"))
    final = res["D"]["final"]
    cfg = Config(**{**final["base_config"], **final["overrides"]})
    with (branch / "results" / "diagnose_tuning_events.csv").open(encoding="utf-8", newline="") as f:
        events = list(csv.DictReader(f))
    # Prefer a long gap with occlusion; also inspect the side-by-side pair.
    examples = []
    for predicate in (lambda e: int(e["gap_steps"]) > 10 and e["after_occlusion"] == "True",
                      lambda e: e["pair_bike"] == "True"):
        event = next((e for e in events if predicate(e) and e not in examples), None)
        if event:
            examples.append(event)
    if not examples and events:
        examples.append(events[0])

    gap_counts = Counter()
    original_oru = solution.oru_reupdate

    def record_oru(x_last, P_last, z_last, z_new, gap, dt, sigma_a, R, H=solution.H_POS):
        gap_counts[int(gap)] += 1
        return original_oru(x_last, P_last, z_last, z_new, gap, dt, sigma_a, R, H)

    evidence = {"split": "tuning", "density": "normal", "config": cfg.as_dict(),
                "seeds": res["seeds"]["tuning"], "examples": []}
    solution.oru_reupdate = record_oru
    try:
        for seed in res["seeds"]["tuning"]:
            env = experiments.make_env(seed, "normal")
            truth, measurements = env.ground_truth(), env.measurements()
            scan_data = scans(env)
            tracker = Tracker(cfg, env.dt)
            outputs, states = [], []
            for scan in scan_data:
                outputs.append(tracker.step(*scan))
                states.append({t["id"]: {"state": t["state"], "missed_steps": t["time_since_update"],
                                         "position_world": np.round(t["x"][:2], 4).tolist()}
                               for t in tracker.tracks})
            for event in examples:
                if int(event["seed"]) != seed:
                    continue
                actor = int(event["actor"])
                ai = list(truth["ids"]).index(actor)
                k = round(float(event["t_s"]) / env.dt)
                start = max(0, k - int(event["gap_steps"]) - 1)
                frames = []
                for f in range(start, min(k + 2, env.n)):
                    actor_meas = truth["meas_actor"][measurements["k"] == f] == actor
                    z, scores, _ = scan_data[f]
                    nearby = [{"id": int(o[0]), "distance_m": round(float(np.linalg.norm(o[1][:2] - truth["pos"][f, ai])), 4)}
                              for o in outputs[f]
                              if np.linalg.norm(o[1][:2] - truth["pos"][f, ai]) <= 4]
                    frames.append({"t_s": round(f * env.dt, 1), "occlusion": round(float(truth["occluded"][f, ai]), 4),
                                   "scorable": bool(truth["scorable"][f, ai]),
                                   "detection_scores": np.round(scores[actor_meas], 4).tolist(),
                                   "detection_positions_world": np.round(z[actor_meas], 4).tolist(),
                                   "nearby_output_tracks": nearby,
                                   "event_track_states": {str(tid): states[f].get(tid)
                                                          for tid in (int(event["old_id"]), int(event["new_id"]))}})
                evidence["examples"].append({"event": event, "frames": frames})
    finally:
        solution.oru_reupdate = original_oru

    total = sum(gap_counts.values())
    evidence["oru_gap_steps_histogram"] = dict(sorted(gap_counts.items()))
    evidence["oru_calls"] = total
    evidence["oru_gap_mean_steps"] = sum(k * v for k, v in gap_counts.items()) / total if total else None
    evidence["oru_gap_max_steps"] = max(gap_counts, default=None)
    path = Path(__file__).with_name(f"{res['mssv']}_tuning_evidence.json")
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
    print("ORU gap histogram:", dict(sorted(gap_counts.items())))
    print("Example events:", [e["event"] for e in evidence["examples"]])


if __name__ == "__main__":
    main()
