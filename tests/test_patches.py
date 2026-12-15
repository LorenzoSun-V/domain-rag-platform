import unittest

import numpy as np
from PIL import Image

from defectgen import patches
from tests.helpers import textured


def crop_with_polygon():
    crop = textured(41, 23, seed=3).convert("RGBA")
    points = np.array([[1.5, 2.0], [39.0, 4.5], [35.0, 21.0], [3.0, 18.5]])
    crop.putalpha(patches.polygon_mask(points, crop.width, crop.height))
    return crop, points


class TransformTest(unittest.TestCase):
    def test_identity_returns_the_crop(self):
        crop, points = crop_with_polygon()
        patch, moved = patches.transform_patch(crop, points)
        self.assertIs(patch, crop)
        np.testing.assert_array_equal(moved, points)

    def test_quarter_turns_are_exact(self):
        crop = textured(41, 23, seed=4).convert("RGBA")
        points = np.array([[0, 0], [41, 0], [41, 23], [0, 23]], dtype=float)   # the whole crop
        turned, _ = patches.transform_patch(crop, points, rotation=90)
        np.testing.assert_array_equal(np.asarray(turned), np.rot90(np.asarray(crop)))
        patch, moved = crop, points
        for _ in range(4):
            patch, moved = patches.transform_patch(patch, moved, rotation=90)
        np.testing.assert_array_equal(np.asarray(patch), np.asarray(crop))
        np.testing.assert_allclose(sorted(map(tuple, moved)), sorted(map(tuple, points)))

    def test_polygon_matches_patch(self):
        crop, points = crop_with_polygon()
        for scale, rotation in [(1.0, 90), (1.0, 270), (1.7, 0), (0.6, 33), (2.0, 200)]:
            patch, moved = patches.transform_patch(crop, points, scale, rotation)
            planned, size = patches.transform_polygon(points, crop.width, crop.height, scale, rotation)
            np.testing.assert_allclose(planned, moved)
            self.assertEqual(size, patch.size)
            alpha = np.asarray(patch.getchannel("A"))
            self.assertTrue(set(np.unique(alpha)) <= {0, 255}, "alpha must be re-rasterised, not interpolated")
            expected = np.asarray(patches.polygon_mask(moved, patch.width, patch.height))
            np.testing.assert_array_equal(alpha, expected)

    def test_window_and_fit(self):
        self.assertEqual(patches.window_size(160, 10), (256, 256))
        self.assertEqual(patches.window_size(320, 109), (416, 256))
        self.assertEqual(patches.window_size(640, 640), (736, 736))
        self.assertTrue(patches.fits(160, 160, 256, 256))
        self.assertFalse(patches.fits(161, 100, 256, 1000))   # window 272 > 256 (F-A-8)

    def test_band_mask(self):
        mask = Image.new("L", (64, 64))
        mask.paste(255, (20, 20, 44, 44))
        band = np.asarray(patches.band_mask(mask, 3)) > 0
        self.assertTrue(band[20, 30] and band[17, 30] and not band[32, 32] and not band[10, 30])


if __name__ == "__main__":
    unittest.main()
