"""Command line: python -m mjbench <collect|validate|evaluate|verify|fault-eval|aggregate|all>"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd

from mjbench import release
from mjbench.collect import collect_dataset, write_dataset
from mjbench.config import DATA_DIR, REPORTS_DIR, RESULTS_DIR, load_params, release_cfg
from mjbench.evaluate import run_evaluation
from mjbench.validation.faults import fault_detection_eval
from mjbench.validation.validators import failed, validate, validation_cfg


def cmd_collect(a, params):
    rel = dict(release_cfg(params, a.version), name=a.version)
    t0 = time.time()
    traj, eps = collect_dataset(params, rel, workers=a.workers)
    out = DATA_DIR / a.version
    write_dataset(traj, eps, out)
    m = release.write_manifest(out, a.version, rel, params, eps, len(traj))
    print(f"[{a.version}] {len(eps)} episodes, {len(traj)} steps, backend={m['experiment']['backends']} "
          f"in {time.time() - t0:.1f}s\n  snapshot_id={m['snapshot_id']}")


def cmd_validate(a, params):
    out = DATA_DIR / a.version
    problems = release.verify(out)
    traj, eps = release.load_dataset(out)
    res = validate(traj, eps, validation_cfg(params))
    report = {
        "dataset_version": a.version, "checksum_problems": len(problems),
        "checks_total": len(res), "checks_passed": sum(r.passed for r in res),
        "checks": {r.name: {"passed": r.passed, "violations": r.violations, "detail": r.detail} for r in res},
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / f"validation_{a.version}.json", "w") as f:
        json.dump(report, f, indent=2)
    for r in res:
        print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.name:32s} {r.detail}")
    for p in problems:
        print("  [FAIL] checksum:", p)
    print(f"[{a.version}] {report['checks_passed']}/{report['checks_total']} checks passed")
    return 0 if report["checks_passed"] == report["checks_total"] and not problems else 1


def cmd_evaluate(a, params):
    m = run_evaluation(DATA_DIR / a.version, RESULTS_DIR / a.version)
    print(f"[{a.version}] overall success {m['overall_success_rate']:.3f} over {m['n_episodes']} episodes "
          f"(snapshot {m['dataset_snapshot_id'][:12]})")
    print(pd.read_csv(RESULTS_DIR / a.version / "summary.csv")[
        ["task", "controller", "n_episodes", "success_rate", "time_to_success_s_mean", "traj_rmse_m_mean"]
    ].round(3).to_string(index=False))


def cmd_verify(a, params):
    problems = release.verify(DATA_DIR / a.version)
    print(f"[{a.version}]", "snapshot intact (SHA-256 OK)" if not problems else problems)
    return 1 if problems else 0


def cmd_fault_eval(a, params):
    traj, eps = release.load_dataset(DATA_DIR / a.version)
    keep = eps.groupby(["task", "controller"], sort=False).head(1)["episode_id"]   # 1 episode per configuration
    sub_t, sub_e = traj[traj["episode_id"].isin(keep)].reset_index(drop=True), eps[eps["episode_id"].isin(keep)]
    rep = fault_detection_eval(sub_t, sub_e, validation_cfg(params), n_per_kind=20)
    rep["dataset_version"] = a.version
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / "fault_detection.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[{a.version}] detected {rep['faults_detected']}/{rep['faults_injected']} injected faults "
          f"({100 * rep['detection_rate']:.0f}%)")
    for k, v in rep["per_kind"].items():
        print(f"    {k:20s} {v['detected']}/{v['injected']}")
    return 0 if rep["detection_rate"] >= 0.95 and not rep["clean_data_failed_checks"] else 1


def cmd_aggregate(a, params):
    frames = [pd.read_csv(RESULTS_DIR / v / "summary.csv") for v in params["release_names"]]
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(RESULTS_DIR / "benchmark_summary.csv", index=False)
    print(out[["dataset_version", "task", "controller", "success_rate", "dataset_snapshot_id"]]
          .assign(dataset_snapshot_id=lambda d: d["dataset_snapshot_id"].str[:12]).round(3).to_string(index=False))


def cmd_all(a, params):
    rc = 0
    for v in params["release_names"]:
        a.version = v
        cmd_collect(a, params)
        rc |= cmd_validate(a, params) or 0
        cmd_evaluate(a, params)
    a.version = params["release_names"][0]
    rc |= cmd_fault_eval(a, params) or 0
    cmd_aggregate(a, params)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mjbench")
    ap.add_argument("command", choices=["collect", "validate", "evaluate", "verify", "fault-eval", "aggregate", "all"])
    ap.add_argument("--version", default="v1")
    ap.add_argument("--workers", type=int, default=max(1, min(2, os.cpu_count() or 1)))
    ap.add_argument("--params", default=None)
    a = ap.parse_args(argv)
    params = load_params(a.params)
    fn = {"collect": cmd_collect, "validate": cmd_validate, "evaluate": cmd_evaluate, "verify": cmd_verify,
          "fault-eval": cmd_fault_eval, "aggregate": cmd_aggregate, "all": cmd_all}[a.command]
    return fn(a, params) or 0


if __name__ == "__main__":
    sys.exit(main())
