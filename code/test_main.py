import unittest

import numpy as np

import main


class TestSpotter(unittest.TestCase):
    def test_patch_shape_and_mask(self):
        rng = np.random.default_rng(0)
        img, mask = main.make_patch(rng, tumor=True)
        self.assertEqual(img.shape, (96, 96, 3))
        self.assertTrue(mask.any())
        _, mask_n = main.make_patch(rng, tumor=False)
        self.assertFalse(mask_n.any())

    def test_features_length(self):
        rng = np.random.default_rng(1)
        img, _ = main.make_patch(rng, tumor=False)
        self.assertEqual(len(main.features(img)), main.GRID * main.GRID * 2)

    def test_model_learns_synthetic_signal(self):
        X, y, _ = main.make_dataset(120, 3)
        Xt, yt, _ = main.make_dataset(60, 99)
        m = main.Logistic().fit(np.array([main.features(x) for x in X]), y)
        acc = ((m.proba(np.array([main.features(x) for x in Xt])) > 0.5)
               .astype(int) == yt).mean()
        self.assertGreater(acc, 0.85)

    def test_saliency_range(self):
        X, y, _ = main.make_dataset(40, 5)
        m = main.Logistic().fit(np.array([main.features(x) for x in X]), y)
        heat, p = main.saliency(m, X[0])
        self.assertEqual(heat.shape, (main.GRID, main.GRID))
        self.assertTrue(0.0 <= p <= 1.0)
        self.assertLessEqual(heat.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
