import unittest

from neurofusion.splits import assign_folds, validate_folds


def fixture():
    return [{"dataset": dataset, "participant_id": str(p), "trial_id": str(t)}
            for dataset in ("a", "b") for p in range(10) for t in range(3)]


class SplitTests(unittest.TestCase):
    def test_deterministic_and_order_invariant(self):
        rows = fixture()
        self.assertEqual(assign_folds(rows), assign_folds(reversed(rows)))

    def test_participant_disjoint_and_balanced(self):
        assignments = assign_folds(fixture())
        self.assertEqual(len(assignments), 20)
        for dataset in ("a", "b"):
            for fold in range(5):
                self.assertEqual(sum(a["dataset"] == dataset and a["fold"] == fold
                                     for a in assignments), 2)
        validate_folds(assignments, 5)

    def test_duplicate_trial_rejected(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            assign_folds(rows + [rows[0]])

    def test_missing_identifier_rejected(self):
        with self.assertRaises(ValueError):
            assign_folds([{"dataset": "a", "participant_id": "", "trial_id": "1"}])

    def test_insufficient_groups_rejected(self):
        with self.assertRaises(ValueError):
            assign_folds(fixture(), folds=11)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            assign_folds([])

    def test_duplicate_assignment_rejected(self):
        assignments = assign_folds(fixture())
        with self.assertRaises(ValueError):
            validate_folds(assignments + [assignments[0]], 5)


if __name__ == "__main__":
    unittest.main()
