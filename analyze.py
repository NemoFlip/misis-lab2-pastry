import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


NAMES = ("Pastry", "ping-pong")
SCENARIOS = ("stable", "churn", "mass")
QUANTITIES = ("hops", "latency_ms", "messages")


def describe(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0,
        "p50": statistics.median(values),
        "p95": ordered[int(0.95 * (len(ordered) - 1))],
    }


def active_data(rows):
    successes = [row for row in rows if row["success"]]
    return {
        "requests": len(rows),
        "success_pct": 100 * len(successes) / len(rows) if rows else None,
        "active": statistics.mean(row["active"] for row in rows) if rows else None,
        **{name: describe([row[name] for row in successes]) for name in QUANTITIES},
    }


def recovery(windows, cfg, scenario):
    if scenario == "stable":
        return None
    start = cfg["gradual_start_s"] if scenario == "churn" else cfg["pulse_s"]
    pulse, width = cfg["pulse_s"], cfg["window_s"]
    reference_end = start - 4 * cfg["churn_mean_offline_s"] if scenario == "churn" else start
    baseline = [row["success_pct"] for row in windows
                if reference_end - 75 <= row["time"] and row["time"] + width <= reference_end
                and row["success_pct"] is not None]
    if not baseline:
        return None
    threshold = statistics.mean(baseline) - cfg["recovery_margin_pp"]
    following = [row for row in windows if row["time"] >= pulse]
    required = cfg["recovery_windows"]
    fallen = False
    for index, row in enumerate(following):
        success = row["success_pct"]
        if success is None or success < threshold:
            fallen = True
            continue
        interval = following[index:index + required]
        if fallen and len(interval) == required and all(
            q["success_pct"] is not None and q["success_pct"] >= threshold for q in interval
        ):
            return {"seconds": row["time"] - pulse, "threshold": threshold, "status": "recovered"}
    return {"seconds": 0 if not fallen else None, "threshold": threshold,
            "status": "not_detected" if not fallen else "censored"}


def analyze(data, cfg):
    by_run, bins = defaultdict(list), defaultdict(list)
    with (data / "lookups.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            values = {name: int(row[name]) for name in ("active", "success")}
            if values["success"]:
                values.update({name: int(row[name]) for name in QUANTITIES})
            run = (int(row["seed"]), row["scenario"], row["algorithm"])
            by_run[run].append(values)
            bins[(*run, int(row["window"]))].append(values)
    control = {}
    with (data / "maintenance.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            control[int(row["seed"]), row["scenario"], row["algorithm"], int(row["window"])] = int(row["messages"])
    states = json.loads((data / "states.json").read_text())
    windows = cfg["duration_s"] // cfg["window_s"]
    output = {}
    for scenario in SCENARIOS:
        output[scenario] = {}
        for name in NAMES:
            seeds = sorted({seed for seed, case, algorithm in by_run if case == scenario and algorithm == name})
            runs = [by_run[seed, scenario, name] for seed in seeds]
            merged = [row for run in runs for row in run]
            metrics = active_data(merged)
            metrics["success_seed_sd"] = describe([active_data(run)["success_pct"] for run in runs])["sd"]
            metrics["hop_dist"] = dict(sorted(Counter(row["hops"] for row in merged if row["success"]).items()))
            metrics["state"] = (describe([states[str(seed)][name] for seed in seeds])
                                if scenario == "stable" else None)
            metrics["maintenance"] = (60 * sum(control.get((seed, scenario, name, window), 0)
                                              for seed in seeds for window in range(windows))
                                       / (len(seeds) * cfg["duration_s"] * metrics["active"]))
            timeline = []
            seed_windows = {seed: [] for seed in seeds}
            for window in range(windows):
                time = window * cfg["window_s"]
                rows = [row for seed in seeds for row in bins.get((seed, scenario, name, window), ())]
                row = active_data(rows)
                previous = range(max(0, window - 3), window + 1)
                total = sum(control.get((seed, scenario, name, index), 0) for index in previous for seed in seeds)
                active_seconds = 0
                for index in previous:
                    mid = [v["active"] for seed in seeds for v in bins.get((seed, scenario, name, index), ())]
                    active_seconds += (statistics.mean(mid) if mid else cfg["nodes"]) * cfg["window_s"] * len(seeds)
                row.update(time=time, maintenance=60 * total / active_seconds)
                timeline.append(row)
                for seed in seeds:
                    sample = active_data(bins.get((seed, scenario, name, window), ()))
                    sample["time"] = time
                    seed_windows[seed].append(sample)
            metrics["timeseries"] = timeline
            metrics["recovery"] = [recovery(seed_windows[seed], cfg, scenario) for seed in seeds]
            output[scenario][name] = metrics
    return output


def main():
    parser = argparse.ArgumentParser(description="Summarize paired experiments and time bins")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("result"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    summary = analyze(args.data, cfg)
    (args.data / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    for scenario, metrics in summary.items():
        for name, row in metrics.items():
            print(scenario, name, row["requests"], round(row["success_pct"], 2),
                  {key: round(row[key]["mean"], 2) for key in QUANTITIES},
                  round(row["maintenance"], 2), row["recovery"])


if __name__ == "__main__":
    main()
