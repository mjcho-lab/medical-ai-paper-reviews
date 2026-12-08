import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiment import dataset_split, evaluate, run


class ExperimentTests(unittest.TestCase):
    def test_split_and_label(self):
        x, y, train, test = dataset_split()
        self.assertEqual(x.shape, (569, 30))
        self.assertEqual(int(y.sum()), 212)
        self.assertFalse(set(train) & set(test))
        self.assertEqual(set(train) | set(test), set(range(569)))
        np.testing.assert_array_equal(train, dataset_split()[2])

    def test_known_metrics(self):
        result = evaluate(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertEqual(result['roc_auc'], 1)
        self.assertAlmostEqual(result['brier_score'], 0.025)
        self.assertEqual(result['confusion_matrix_at_0.5'], [[2, 0], [0, 2]])

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run(directory)
            self.assertEqual(len(report['models']), 3)
            for filename in ('metrics.json', 'predictions.csv', 'calibration.png'):
                self.assertGreater((Path(directory) / filename).stat().st_size, 0)
            for metrics in report['models'].values():
                self.assertTrue(0 <= metrics['brier_score'] <= 1)


if __name__ == '__main__':
    unittest.main()
