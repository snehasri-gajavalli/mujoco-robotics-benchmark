"""Pytest dataset-validation suite: one targeted failure case per integrity check (16 checks),
plus clean-data, schema and fault-injection acceptance tests."""
import numpy as np
import pytest

from mjbench import schema as S
from mjbench.validation import validators as V
from mjbench.validation.faults import KINDS, fault_detection_eval


def _res(df, eps, vcfg):
    return {r.name: r for r in V.validate(df, eps, vcfg)}


def test_at_least_ten_checks_registered():
    assert len(V.CHECKS) >= 10


def test_clean_dataset_passes_every_check(clean, vcfg):
    df, eps = clean
    res = V.validate(df, eps, vcfg)
    assert all(r.passed for r in res), [(r.name, r.detail) for r in res if not r.passed]


def _ep0(df):
    return np.flatnonzero((df["episode_id"] == df["episode_id"].iloc[0]).to_numpy())


def m_required_columns(df, eps):
    return df.drop(columns=["q1"]), eps

def m_no_missing_values(df, eps):
    df.loc[3, "q1"] = np.nan; return df, eps

def m_numeric_dtypes(df, eps):
    df["q1"] = df["q1"].astype(str); return df, eps

def m_finite_values(df, eps):
    df.loc[5, "qd2"] = np.inf; return df, eps

def m_step_index_contiguous(df, eps):
    df.loc[4, "step"] = 99; return df, eps

def m_timestamps_valid(df, eps):
    df.loc[2, "t"] = -1.0; return df, eps

def m_sampling_rate(df, eps):
    ix = _ep0(df); df.loc[ix, "t"] = df.loc[ix, "t"] * 1.5; return df, eps

def m_joint_position_limits(df, eps):
    df.loc[7, "q4"] = 1.0; return df, eps

def m_joint_velocity_bounds(df, eps):
    df.loc[3, "qd1"] = 10.0; return df, eps

def m_velocity_consistency(df, eps):
    ix = _ep0(df); df.loc[ix, S.QD_COLS] = df.loc[ix, S.QD_COLS] * (180 / np.pi); return df, eps

def m_action_bounds(df, eps):
    df.loc[2, "a1"] = 9.0; return df, eps

def m_ee_fk_consistency(df, eps):
    df.loc[6, "ee_x"] += 0.05; return df, eps

def m_workspace_bounds(df, eps):
    df.loc[4, "ee_z"] = 5.0; return df, eps

def m_state_continuity(df, eps):
    df.loc[10, "q1"] += 1.0; return df, eps

def m_object_continuity(df, eps):
    df.loc[10, "obj_x"] += 0.5; return df, eps

def m_episode_metadata_consistency(df, eps):
    eps.loc[0, "n_steps"] += 1; return df, eps


MUTATORS = {f.__name__[2:]: f for f in [
    m_required_columns, m_no_missing_values, m_numeric_dtypes, m_finite_values, m_step_index_contiguous,
    m_timestamps_valid, m_sampling_rate, m_joint_position_limits, m_joint_velocity_bounds,
    m_velocity_consistency, m_action_bounds, m_ee_fk_consistency, m_workspace_bounds, m_state_continuity,
    m_object_continuity, m_episode_metadata_consistency]}


def test_every_check_has_a_failure_case():
    assert set(MUTATORS) == {c.__name__ for c in V.CHECKS}


@pytest.mark.parametrize("name", sorted(MUTATORS))
def test_check_detects_its_fault(name, clean, vcfg):
    df, eps = MUTATORS[name](*clean)
    r = _res(df, eps, vcfg)[name]
    assert not r.passed and r.violations != 0, f"{name} missed its injected fault"


@pytest.mark.parametrize("name", sorted(MUTATORS))
def test_check_passes_on_clean_data(name, clean, vcfg):
    assert _res(*clean, vcfg)[name].passed


def test_hundred_injected_faults_detected_at_least_95_percent(clean, vcfg):
    rep = fault_detection_eval(*clean, vcfg, n_per_kind=20, seed=7)
    assert rep["faults_injected"] == 100
    assert not rep["clean_data_failed_checks"]
    assert rep["detection_rate"] >= 0.95, rep["missed"]
    assert set(rep["per_kind"]) == set(KINDS)
