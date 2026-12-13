import json

import numpy as np
import pandas as pd
import pytest

from lss.ca import ElementaryCA, LifeLikeCA
from lss.cli import build_parser
from lss.config import ModelConfig
from lss.models.conv import build_model
from lss.reliability import binomial_upper, calibrate, local_rollout, losses
from lss.train import save_ensemble


def test_online_identification():
    rng = np.random.default_rng(7)
    for ca in [ElementaryCA(r) for r in range(256)] + [
        LifeLikeCA(),
        LifeLikeCA("B06/S18"),
    ]:
        x = ca.sample_states(6, 9, rng)
        pred, calls, table = local_rollout(ca, x, 8)
        assert np.array_equal(pred, ca.run(x, 8))
        assert 0 < calls <= len(table) - table.count(-1)


def test_worst_frame_and_density():
    x = np.array([[[1, 0], [1, 0], [0, 1]]])
    y = x.copy()
    y[:, 1] = [0, 1]
    errors = losses(x, y)
    assert errors["cell"][0] == 1
    assert errors["density"][0] == 0


def test_selective_risk():
    assert binomial_upper(0, 0, 0.05) == 1
    assert binomial_upper(0, 10, 0.05) == pytest.approx(1 - 0.05**0.1)
    s = dict(all=np.zeros(200), score=np.arange(200))
    failed = np.arange(200) >= 100
    gate, rows = calibrate(s, s, failed, 0.1, 0.05)
    assert len(rows) == 10
    assert gate.accepted == 100
    assert gate.upper == pytest.approx(1 - 0.005**0.01)
    assert not failed[gate.select(s)].any()
    assert calibrate(s, s, failed, 0.001, 0.05)[0] is None


def test_audit_cli(tmp_path):
    cfg = ModelConfig(hidden=4, depth=1, kernel=3)
    save_ensemble(tmp_path, [build_model(cfg, 1) for _ in range(2)], cfg, 1, "eca", 30)
    args = build_parser().parse_args(
        [
            "audit",
            "--checkpoint",
            str(tmp_path),
            "--out",
            str(tmp_path),
            "--device",
            "cpu",
            "--samples",
            "5",
            "--pilot",
            "3",
            "--calibration",
            "4",
            "--size",
            "9",
            "--horizon",
            "2",
            "--probe",
            "1",
        ]
    )
    args.func(args)
    info = json.loads((tmp_path / "audit.json").read_text())
    assert info["gate"] is None and info["calibration_steps"] == 8
    df = pd.read_csv(tmp_path / "comparison.csv")
    policy = df[df.method == "policy"]
    assert len(policy) == 3 and (policy.oracle_steps == 10).all()
    assert policy.accepted_risk.isna().all()
    assert (policy.failure_rate == 0).all()
    curves = pd.read_csv(tmp_path / "frontier.csv")
    assert (curves[curves.oracle_steps == 10].failure_rate == 0).all()
