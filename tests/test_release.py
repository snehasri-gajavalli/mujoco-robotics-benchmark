import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from mjbench import release
from mjbench.collect import collect_dataset, write_dataset
from mjbench.config import DATA_DIR
from mjbench.evaluate import run_evaluation
from mjbench.validation.validators import failed, validate


def test_config_meets_benchmark_spec(params):
    g, rels = params["global"], params["releases"]
    assert len(g["tasks"]) == 3 and len(g["controllers"]) == 3 and len(g["seeds"]) == 5
    assert len(rels) >= 3 and list(rels) == params["release_names"]
    for name, r in rels.items():
        n = len(g["tasks"]) * len(g["controllers"]) * len(g["seeds"]) * r["episodes_per_seed"]
        assert n >= 300, f"{name}: only {n} episodes"


@pytest.fixture()
def snapshot(tmp_path, params, rel):
    traj, eps = collect_dataset(params, rel, tasks=["reach"], seeds=[0, 1], episodes_per_seed=2)
    write_dataset(traj, eps, tmp_path)
    release.write_manifest(tmp_path, "v1", rel, params, eps, len(traj))
    return tmp_path


def test_manifest_records_sha256_and_metadata(snapshot):
    m = release.load_manifest(snapshot)
    for name in ("trajectories.csv", "episodes.csv"):
        assert m["files"][name]["sha256"] == release.sha256_file(snapshot / name)
    assert m["experiment"]["release_config"]["episodes_per_seed"] == 7
    assert len(m["snapshot_id"]) == 64 and release.verify(snapshot) == []


def test_tampering_is_detected(snapshot):
    p = snapshot / "trajectories.csv"
    p.write_text(p.read_text().replace("reach", "rEach", 1))
    assert any("mismatch" in x for x in release.verify(snapshot))


def test_collection_is_bit_reproducible(tmp_path, params, rel, snapshot):
    traj, eps = collect_dataset(params, rel, tasks=["reach"], seeds=[0, 1], episodes_per_seed=2, workers=2)
    other = tmp_path / "again"
    write_dataset(traj, eps, other)
    for name in release.DATA_FILES:
        assert release.sha256_file(other / name) == release.sha256_file(snapshot / name)


def test_results_link_to_exact_snapshot(snapshot, tmp_path):
    out = tmp_path / "res"
    metrics = run_evaluation(snapshot, out)
    m = release.load_manifest(snapshot)
    assert metrics["dataset_snapshot_id"] == m["snapshot_id"]
    for f in ("episode_metrics.csv", "summary.csv"):
        df = pd.read_csv(out / f)
        assert set(df["dataset_snapshot_id"]) == {m["snapshot_id"]}
        assert set(df["trajectories_sha256"]) == {m["files"]["trajectories.csv"]["sha256"]}


def test_evaluation_metrics_are_sane(snapshot, tmp_path):
    run_evaluation(snapshot, tmp_path / "res")
    em = pd.read_csv(tmp_path / "res" / "episode_metrics.csv")
    assert len(em) == 12 and em["success"].dtype == bool
    ok = em[em["success"]]
    assert (ok["time_to_success_s"] > 0).all() and (em["traj_rmse_m"] >= 0).all()


# --- run against the real, released datasets when they exist -----------------------------------
RELEASED = sorted(p for p in DATA_DIR.glob("v*") if (p / "manifest.json").exists())


@pytest.mark.skipif(not RELEASED, reason="no released datasets built yet (run `python -m mjbench all`)")
@pytest.mark.parametrize("path", RELEASED, ids=lambda p: p.name)
def test_released_dataset_is_intact_and_valid(path, vcfg):
    assert release.verify(path) == []
    traj, eps = release.load_dataset(path)
    assert len(eps) >= 300
    assert failed(validate(traj, eps, vcfg)) == []
