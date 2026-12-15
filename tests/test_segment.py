import unittest

import cv2
import numpy as np

from defectgen.segment import CHECKS, compare_geometry, compare_geometry_strict, mask_to_polygon


def shape(length, width, angle=0.0):
    return {"length": float(length), "width": float(width), "angle": float(angle)}


class StrictCheckTest(unittest.TestCase):
    def accepted(self, check, target, measured):
        return check(target, measured)[1]

    def test_same_shape(self):
        error, accepted = compare_geometry_strict(shape(100, 10, 30), shape(100, 10, 30))
        self.assertEqual((error, accepted), (0.0, True))
        self.assertIs(CHECKS["strict"], compare_geometry_strict)

    def test_length_ratio(self):
        line = shape(100, 10)
        for length, strict, original in ((65, False, True), (72, True, True), (155, False, True), (148, True, True)):
            self.assertEqual(self.accepted(compare_geometry_strict, line, shape(length, 10)), strict, length)
            self.assertEqual(self.accepted(compare_geometry, line, shape(length, 10)), original, length)

    def test_elongated_width_and_aspect(self):
        line = shape(100, 10)
        self.assertFalse(self.accepted(compare_geometry_strict, line, shape(100, 25)))   # width ratio 2.5
        self.assertTrue(self.accepted(compare_geometry, line, shape(100, 25)))
        self.assertFalse(self.accepted(compare_geometry_strict, shape(100, 40), shape(100, 60)))   # aspect 0.6
        self.assertTrue(self.accepted(compare_geometry, shape(100, 40), shape(100, 60)))

    def test_angle_wraps_at_180(self):
        line = shape(100, 10, 5)
        self.assertTrue(self.accepted(compare_geometry_strict, line, shape(100, 10, 170)))   # 15 degrees apart
        self.assertFalse(self.accepted(compare_geometry_strict, line, shape(100, 10, 40)))   # 35 degrees apart

    def test_round_target(self):
        dot = shape(40, 40)
        self.assertFalse(self.accepted(compare_geometry_strict, dot, shape(40, 15)))   # aspect 0.375 < 0.5
        self.assertTrue(self.accepted(compare_geometry_strict, dot, shape(40, 30, 77)))   # angle ignored


class MaskToPolygonTest(unittest.TestCase):
    def test_area_follows_pixel_borders(self):
        for top, left, height, width in ((5, 5, 5, 10), (3, 2, 1, 20)):   # the second is one pixel wide
            mask = np.zeros((30, 30), np.uint8)
            mask[top:top + height, left:left + width] = 1
            polygon = mask_to_polygon(mask)
            # The 4x trace runs through pixel centres, so each side comes in by 1/8 px: a one-pixel
            # line keeps about 3/4 of its area instead of collapsing to a segment.
            expected = (height - 0.25) * (width - 0.25)
            self.assertAlmostEqual(cv2.contourArea(polygon.astype(np.float32)), expected, delta=0.05 * expected)
            np.testing.assert_allclose(polygon.min(axis=0), [left, top], atol=0.5)
            np.testing.assert_allclose(polygon.max(axis=0), [left + width, top + height], atol=0.5)


if __name__ == "__main__":
    unittest.main()
