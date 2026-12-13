import json

import numpy as np
import pandas as pd
import pytest

from lss.ca import LifeLikeCA
from lss.cli import main
from lss.experiments.burgers import fields, restrict, solve
from lss.experiments.discovery import evaluate_rule, replicator


def test_highlife_control():
    seed = replicator()
    assert evaluate_rule(LifeLikeCA("B36/S23").rule_id, seed)["verified"]
    assert not evaluate_rule(LifeLikeCA().rule_id, seed)["verified"]


def test_paired_search(tmp_path):
    main(["discover", "--budget", "10", "--trials", "1", "--out", str(tmp_path)])
    frame = pd.read_csv(tmp_path / "search.csv")
    assert (frame.groupby("method").rule_id.nunique() == 10).all()
    shared = frame[frame["query"] <= 8]
    assert shared.rule_id.nunique() == 8
    assert shared.signature.nunique() <= 8
    assert json.loads((tmp_path / "summary.json").read_text())["search_steps"] == 720


def test_predict_then_learn(tmp_path):
    main(
        [
            "continual",
            "--rounds",
            "2",
            "--rules",
            "30,90",
            "--batch",
            "8",
            "--queries",
            "2",
            "--out",
            str(tmp_path),
        ]
    )
    frame = pd.read_csv(tmp_path / "stream.csv")
    assert frame.groupby("method").queried.sum().to_dict() == dict(
        frozen=0, random=8, uncertainty=8
    )
    assert frame.iloc[:3].final.nunique() == 1
    assert frame.iloc[:3].uncertainty.nunique() == 1
    assert frame[frame.method == "frozen"].indices.isna().all()


def test_physics_conservation_and_refinement():
    coeff = np.array([[0.3, 0, 0, 0.1, 0, 0]])
    x = fields(coeff, 128)
    np.testing.assert_allclose(x, restrict(fields(coeff, 256), 128), atol=1e-14)
    y, _ = solve(x + 0.2, 0.003)
    np.testing.assert_allclose(y.mean(-1), 0.2, atol=1e-13)
    assert (y**2).mean() < ((x + 0.2) ** 2).mean()
    np.testing.assert_allclose(solve(np.ones_like(x), 0.003)[0], 1)
    with pytest.raises(ValueError):
        solve(x, 0)


@pytest.mark.parametrize("fraction", [0, 1])
def test_physics_routing(tmp_path, fraction):
    main(
        [
            "burgers",
            "--fine",
            "128",
            "--epochs",
            "2",
            "--train",
            "4",
            "--samples",
            "3",
            "--fraction",
            str(fraction),
            "--out",
            str(tmp_path),
        ]
    )
    for name in ["iid", "lower_viscosity"]:
        data = np.load(tmp_path / f"{name}.npz")
        assert data["routed"].sum() == 3 * fraction
        np.testing.assert_allclose(
            data["hybrid"], data["reference" if fraction else "learned"], atol=1e-7
        )
        np.testing.assert_allclose(data["learned"].mean(-1), 0, atol=1e-6)
