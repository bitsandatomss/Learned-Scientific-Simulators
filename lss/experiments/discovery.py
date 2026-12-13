"""Surrogate-guided rule search around a known HighLife replicator."""

from hashlib import sha256

import numpy as np
import pandas as pd

from lss.ca import LifeLikeCA
from lss.train import write_json


def replicator():
    rows = ("00111", "01001", "10001", "10010", "11100")
    return np.pad(np.array([list(row) for row in rows], dtype=np.uint8), 37)


def copies(seed, offsets):
    return sum(np.roll(seed, (d, d), (0, 1)) for d in offsets)


def evaluate_rule(rule, seed):
    history = LifeLikeCA.from_id(rule).run(seed, 36)
    scores = []
    for t, offsets in [(12, (-2, 2)), (36, (-6, -2, 2, 6))]:
        target = copies(seed, offsets)
        if target.max() > 1:
            raise ValueError("copies must have disjoint live cells")
        y = history[t]
        scores.append(float(2 * (y * target).sum() / (y.sum() + target.sum())))
    return dict(
        two=scores[0],
        four=scores[1],
        verified=min(scores) == 1,
        signature=sha256(history.tobytes()).hexdigest(),
    )


def extended_check(rule, seed):
    """Check a later milestone that never contributes to the search objective."""
    x = np.pad(seed, 48)
    reference = LifeLikeCA("B36/S23")
    candidate = LifeLikeCA.from_id(rule)
    a = reference.run(x, 84)
    b = candidate.run(x, 84)
    return dict(
        rule=candidate.description,
        reference=reference.description,
        matched_through_36=bool(np.array_equal(a[:37], b[:37])),
        matched_through_84=bool(np.array_equal(a, b)),
        eight_exact=bool(np.array_equal(b[-1], copies(x, range(-14, 15, 4)))),
        holdout_steps=168,
    )


def propose(features, chosen, values):
    """Kernel ridge mean plus posterior standard deviation for exploration."""
    dist = np.abs(features[:, None] - features[chosen]).sum(-1)
    k = np.exp(-dist / 2)
    weights = np.linalg.solve(k[chosen] + 0.01 * np.eye(len(chosen)), k.T)
    mean = np.asarray(values) @ weights
    std = np.sqrt(np.maximum(0, 1 - (k * weights.T).sum(1)))
    acquisition = mean + 0.25 * std
    acquisition[chosen] = -np.inf
    return int(acquisition.argmax())


def discover(out, rng, budget=64, trials=3):
    if not 1 <= budget <= 1024 or trials < 1:
        raise ValueError("use 1..1024 evaluations and positive trials")
    seed = replicator()
    bits = np.array([4, 5, 6, 7, 8, 13, 14, 15, 16, 17])
    features = (np.arange(1024)[:, None] >> np.arange(10)) & 1
    rules = LifeLikeCA().rule_id + features @ (1 << bits)
    rows = []
    for trial in range(trials):
        order = rng.permutation(len(rules))
        for method in ["random", "guided"]:
            chosen, values = [], []
            for i in range(budget):
                idx = (
                    i
                    if method == "random" or i < 8
                    else propose(features[order], chosen, values)
                )
                rule = int(rules[order[idx]])
                result = evaluate_rule(rule, seed)
                chosen.append(idx)
                values.append(0.7 * result["two"] + 0.3 * result["four"])
                rows.append(
                    dict(
                        trial=trial,
                        method=method,
                        query=i + 1,
                        rule_id=rule,
                        rule=LifeLikeCA.from_id(rule).description,
                        **result,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "search.csv", index=False)
    verified = df[df.verified].drop_duplicates("rule_id")
    for row in verified.itertuples():
        history = LifeLikeCA.from_id(row.rule_id).run(seed, 36)
        np.savez_compressed(out / f"rule_{row.rule_id}.npz", states=history)
        write_json(out / f"extended_{row.rule_id}.json", extended_check(row.rule_id, seed))
    summary = dict(
        verified_rules=len(verified),
        distinct_histories=verified.signature.nunique(),
        search_steps=len(df) * 36,
        export_replay_steps=len(verified) * 36,
        trials=[],
    )
    for (trial, method), group in df.groupby(["trial", "method"]):
        hits = group[group.verified]
        summary["trials"].append(
            dict(
                trial=int(trial),
                method=method,
                hits=len(hits),
                first=int(hits["query"].min()) if len(hits) else None,
            )
        )
    write_json(out / "summary.json", summary)
    return summary
