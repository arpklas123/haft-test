import copy
import argparse
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from haft.core import (CNN, HAFTConfig, MemoryBank, episode_batches, exposure, haft_policy,
                       membership_auc, random_batches, restore, scores, seed_all, snapshot, train)
from haft.data import balanced_indices
from haft.run import experiment, provenance


class HAFTTests(unittest.TestCase):
    def setUp(self):
        seed_all(21)
        torch.set_num_threads(2)

    def test_recency_uses_last_seen_step_and_preserves_budget(self):
        ids = np.arange(500)
        e = episode_batches(ids, 4, 50, 21)
        core = [[9999] * 50 for _ in range(160)]
        early, late = exposure(e + core, ids), exposure(core + e, ids)
        self.assertTrue(all(v["count"] == 4 for v in early.values()))
        cfg = HAFTConfig()
        pe, pl = haft_policy(early, 200, cfg), haft_policy(late, 200, cfg)
        self.assertLess(pe["lr"], pl["lr"])
        self.assertEqual(pe["config"]["steps"], pl["config"]["steps"])
        self.assertEqual(haft_policy(early, 200, cfg, False)["lr"], cfg.base_lr)
        self.assertEqual(haft_policy(late, 200, cfg, False)["lr"], cfg.base_lr)
        self.assertEqual(haft_policy({}, 0, cfg, False)["lr"], cfg.base_lr)
        with self.assertRaises(ValueError):
            haft_policy({0: {"count": 0, "first_step": -1, "last_step": -1}}, 200, cfg)

    def test_replay_restores_adam_and_rng(self):
        model = CNN(2)
        opt = torch.optim.Adam(model.parameters(), lr=0.0003)
        x, y = torch.randn(12, 3, 32, 32), torch.arange(12) % 10
        train(model, opt, x, y, [[0, 1, 2], [3, 4, 5]], torch.device("cpu"))
        cp = snapshot(model, opt, 2)
        expected_random = torch.rand(3)
        train(model, opt, x, y, [[6, 7, 8], [9, 10, 11]], torch.device("cpu"))
        expected = copy.deepcopy(model.state_dict())
        # Training a different suffix before restore must not contaminate replay.
        train(model, opt, x, y, [[0, 1, 2]], torch.device("cpu"))
        restore(model, opt, cp)
        self.assertTrue(torch.equal(expected_random, torch.rand(3)))
        train(model, opt, x, y, [[6, 7, 8], [9, 10, 11]], torch.device("cpu"))
        self.assertTrue(all(torch.equal(expected[k], v) for k, v in model.state_dict().items()))

    def test_memory_self_exclusion_and_deletion(self):
        ids = np.arange(7)
        features = torch.eye(7)
        labels = torch.tensor([0, 1, 1, 1, 1, 1, 2])
        bank = MemoryBank(ids, labels, features)
        result = bank.probabilities(np.array([0]), features[:1], k=5)
        self.assertEqual(float(result[0, 0]), 0.0)
        deleted = bank.delete(np.array([0]))
        self.assertNotIn(0, deleted.ids)
        self.assertEqual(len(bank.ids), 7)
        self.assertEqual(len(deleted.ids), 6)

    def test_gap_and_mia_with_known_answers(self):
        p = torch.tensor([[0.8, 0.2], [0.1, 0.9]])
        ref = torch.tensor([[0.5, 0.5], [0.3, 0.7]])
        result = scores(p, torch.tensor([0, 1]), ref)
        self.assertAlmostEqual(result["gap"], 0.25)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(membership_auc(torch.tensor([1., 1.]), torch.tensor([1., 1.])), 0.5)
        self.assertEqual(membership_auc(torch.tensor([2., 3.]), torch.tensor([0., 1.])), 1.0)
        self.assertEqual(membership_auc(torch.tensor([0., 1.]), torch.tensor([2., 3.])), 0.0)

    def test_batches_reproducible_and_retain_only(self):
        ids = np.arange(20, 40)
        a = random_batches(ids, 50, 5, 21)
        self.assertEqual(a, random_batches(ids, 50, 5, 21))
        self.assertTrue(set(i for b in a for i in b).issubset(set(ids)))
        self.assertEqual(len(a), 50)

    def test_bad_hyperparameters_rejected(self):
        for kwargs in [{"tau": 0}, {"base_lr": float("nan")}, {"low": 2, "high": 1}]:
            with self.assertRaises(ValueError):
                HAFTConfig(**kwargs)

    def test_stratified_splits_have_no_overlap(self):
        labels = np.repeat(np.arange(10), 100)
        rng = np.random.default_rng(21)
        a = balanced_indices(labels, 50, rng)
        b = balanced_indices(labels, 20, rng, set(a))
        self.assertEqual(len(set(a) & set(b)), 0)
        self.assertTrue(np.array_equal(np.bincount(labels[a]), np.full(10, 50)))
        self.assertTrue(np.array_equal(np.bincount(labels[b]), np.full(10, 20)))

    def test_public_evaluation_rejects_changed_frozen_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            lock = Path(directory) / "lock.json"
            config.write_text(json.dumps({"haft": {}}), encoding="utf-8")
            lock.write_text(json.dumps(provenance(config)), encoding="utf-8")
            config.write_text(json.dumps({"haft": {"tau": 40}}), encoding="utf-8")
            args = argparse.Namespace(config=str(config), evaluation="public", lock=lock)
            with self.assertRaisesRegex(ValueError, "changed after freeze"):
                experiment(args)


if __name__ == "__main__":
    unittest.main()
