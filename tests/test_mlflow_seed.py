"""The committed MLflow snapshot (mlflow_seed/) that seeds an empty server on first start."""
import json
import sqlite3

import pytest

from tests.helpers import ROOT, load_yaml

SEED = ROOT / "mlflow_seed"
CFG = load_yaml("train.yaml")
MLFLOW = CFG["mlflow"]
PREFIX = "mlflow-artifacts:/"   # server-relative URIs, resolved against --artifacts-destination
ACTIVE = "lifecycle_stage = 'active'"


@pytest.fixture(scope="module")
def db():
    path = SEED / "mlflow.db"
    assert path.exists(), f"{path} missing: it is committed so a fresh clone shows the MLflow runs"
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    yield con
    con.close()


def artifact_dir(uri: str):
    """mlflow-artifacts:/<path> -> mlflow_seed/artifacts/<path>."""
    assert uri.startswith(PREFIX), f"not portable (absolute path?): {uri}"
    return SEED / "artifacts" / uri.removeprefix(PREFIX)


def test_seed_has_mission_experiments(db):
    names = {n for (n,) in db.execute(f"select name from experiments where {ACTIVE}")}
    wanted = {MLFLOW["experiments"][k] for k in ("lr", "lgbm", "xgb", "final")}
    assert wanted <= names    # mission checklist: 3 or more experiments in the MLflow UI
    runs = db.execute(f"select count(*) from runs where {ACTIVE}").fetchone()[0]
    assert runs >= 27         # 27 comparison runs plus monotonic and final runs


def test_seed_registry_points_at_the_shipped_final_run(db):
    reg = MLFLOW["registry"]
    rows = db.execute(
        "select v.run_id, v.storage_location from registered_model_aliases a "
        "join model_versions v on v.name = a.name and v.version = a.version "
        "where a.name = ? and a.alias = ?", (reg["model_name"], reg["alias"])).fetchall()
    assert len(rows) == 1, "production alias missing in the seed"
    run_id, storage = rows[0]
    summary = json.loads((ROOT / CFG["outputs"]["final_summary"]).read_text())
    assert run_id == summary["mlflow_run_id"], "seed and final_summary.json disagree: refresh it"
    assert (artifact_dir(storage) / "MLmodel").exists()


def test_seed_production_version_has_the_stage_tag(db):
    """Mission wording: the final model is registered with a Production (or Staging) tag."""
    reg, stage = MLFLOW["registry"], MLFLOW["registry"]["stage_tag"]
    row = db.execute(
        "select t.value from registered_model_aliases a join model_version_tags t "
        "on t.name = a.name and t.version = a.version "
        "where a.name = ? and a.alias = ? and t.key = ?",
        (reg["model_name"], reg["alias"], stage["key"])).fetchone()
    assert row == (stage["production"],), "refresh mlflow_seed/ after python -m src.models.registry"


def test_seed_artifacts_are_portable_and_present(db):
    uris = [u for (u,) in db.execute("select artifact_location from experiments")]
    uris += [u for (u,) in db.execute(f"select artifact_uri from runs where {ACTIVE}")]
    for uri in uris:
        artifact_dir(uri)     # fails on host-specific paths
    final = db.execute("select r.artifact_uri from runs r join tags t on t.run_uuid = r.run_uuid "
                       "where t.key = 'stage' and t.value = 'final'").fetchall()
    assert final and all(artifact_dir(u).is_dir() for (u,) in final)


def test_seed_final_run_names_carry_their_model_version(db):
    """v1.0 and v2.0 final runs share nextstep-final: the name suffix tells them apart in the UI."""
    rows = db.execute(
        "select r.name, p.value from runs r "
        "join tags t on t.run_uuid = r.run_uuid and t.key = 'stage' and t.value = 'final' "
        "join params p on p.run_uuid = r.run_uuid and p.key = 'model_version' "
        f"where r.{ACTIVE}").fetchall()
    assert rows, "no final runs in the seed"
    for name, version in rows:
        assert name.endswith(f"__final__v{version}"), name
    summary = json.loads((ROOT / CFG["outputs"]["final_summary"]).read_text())
    assert summary["mlflow_run_name"] in {name for name, _ in rows}
    # The registry copies the run name into a version tag (src/models/registry.py): keep them equal
    tags = db.execute(
        "select t.value, r.name from model_version_tags t join model_versions v "
        "on v.name = t.name and v.version = t.version join runs r on r.run_uuid = v.run_id "
        "where t.key = 'run_name'").fetchall()
    assert tags and all(tag == name for tag, name in tags), tags
