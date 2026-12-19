"""Guard the paired comparison of fused and layer-wise propagation."""

import unittest
from copy import deepcopy

from scripts.analyze_dcrn_placement import DESIGN, PROBES, TERMS, validate
from scripts.run_dcrn import branch_weights
from tests.test_dcrn_gamma import record


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.runs = {}
        for label, (corr, prop, gamma) in DESIGN.items():
            r = record(gamma)
            r.update(correlation_mode=corr, propagation_mode=prop)
            r["config"]["propagation_mode"] = prop
            if corr == "branches":
                r["config"]["branch_weights"] = list(branch_weights("dblp"))
            g = dict(
                other_norm=1,
                total_norm=1 + gamma,
                propagation_ratio=gamma,
                propagation_cosine=1 if gamma else None,
            )
            for key in TERMS:
                g[f"raw_{key}"] = 1
                g[f"weighted_{key}"] = {"propagation": gamma, "kl": 10}.get(key, 1)
            r["gradients"] = [dict(epoch=epoch, **g) for epoch in PROBES]
            self.runs[label] = r

    def test_complete_pairs_and_placement(self):
        validate(self.runs)
        for field, value in (
            ("source_sha256", "other"),
            ("checkpoint_sha256", "other"),
            ("propagation_mode", "fused"),
            ("correlation_mode", "branches"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(dict(self.runs, C=dict(self.runs["C"], **{field: value})))
        self.runs.pop("D")
        with self.assertRaises(ValueError):
            validate(self.runs)

    def test_detect_mismatched_first_gradients_and_branch_coefficients(self):
        runs = deepcopy(self.runs)
        g = runs["E"]["gradients"][0]
        g["raw_sample"] = g["weighted_sample"] = 2
        with self.assertRaisesRegex(ValueError, "initial sample"):
            validate(runs)
        self.runs["F"]["config"]["branch_weights"][0] = 1
        with self.assertRaisesRegex(ValueError, "configuration"):
            validate(self.runs)
