"""Automated verification of intersections, collisions, and form input.

Run all tests from the project directory: python -m unittest -v
"""
import unittest
import numpy as np

from geometry import Cone, Cylinder, Pose
from intersection import intersection_curves, cylinder_residual
from collision import classify_collision
from main import make_body, PRESETS


class InteractionTests(unittest.TestCase):
    def setUp(self):
        self.cone = Cone(4, 10)

    def verify_curve_points(self, cone, cylinder):
        curves = intersection_curves(cone, cylinder)
        self.assertTrue(curves, "Expected at least one intersection polyline")
        points = np.concatenate(curves)
        # Each refined vertex must lie on both finite body boundaries.
        self.assertTrue(np.all(cone.on_surface(points, tolerance=1e-6)))
        self.assertLess(float(np.max(np.abs(cylinder_residual(cylinder, points)))), 1e-6)
        return points, curves

    def test_crossing_curves(self):
        cyl = Cylinder(2, 8, Pose((-4, 0, 4), (0, 90, 0)))
        self.verify_curve_points(self.cone, cyl)
        self.assertEqual(classify_collision(self.cone, cyl), "overlapping")

    def test_inclined_curves(self):
        cone = Cone(4, 10, Pose((2, -1, 1), (18, 25, 30)))
        cyl = Cylinder(2, 8, Pose((-1, 0, 4), (25, 80, 10)))
        self.verify_curve_points(cone, cyl)
        self.assertEqual(classify_collision(cone, cyl), "overlapping")

    def test_parallel_offset(self):
        cyl = Cylinder(2.5, 2, Pose((-4, 0, 4)))
        self.verify_curve_points(self.cone, cyl)

    def test_cylinder_caps_analytic_circles(self):
        cyl = Cylinder(2.5, 2, Pose((0, 0, 4)))
        points, curves = self.verify_curve_points(self.cone, cyl)
        self.assertEqual(len(curves), 2)
        for z, radius in [(4, 2.4), (6, 1.6)]:
            p = points[np.isclose(points[:, 2], z, atol=1e-7)]
            self.assertGreater(len(p), 100)
            np.testing.assert_allclose(np.hypot(p[:, 0], p[:, 1]), radius, atol=1e-6)
        self.assertTrue(np.all(np.isclose(points[:, 2], 4) |
                               np.isclose(points[:, 2], 6)))

    def test_cone_base_intersection(self):
        cyl = Cylinder(2, 2, Pose((3, 0, -1)))
        points, _ = self.verify_curve_points(self.cone, cyl)
        self.assertTrue(np.any(np.isclose(points[:, 2], 0, atol=1e-8)))
        self.assertTrue(np.any(points[:, 2] > 0.1))

    def test_separated(self):
        cyl = Cylinder(2, 8, Pose((12, 0, 0)))
        self.assertEqual(classify_collision(self.cone, cyl), "separated")
        self.assertEqual(intersection_curves(self.cone, cyl), [])

    def test_apex_contact(self):
        cyl = Cylinder(2, 3, Pose((0, 0, 10)))
        self.assertEqual(classify_collision(self.cone, cyl), "touching")

    def test_rim_contact(self):
        cyl = Cylinder(2, 3, Pose((6, 0, 0)))
        self.assertEqual(classify_collision(self.cone, cyl), "touching")

    def test_small_gap(self):
        cyl = Cylinder(2, 3, Pose((6.1, 0, 0)))
        self.assertEqual(classify_collision(self.cone, cyl), "separated")

    def test_small_overlap(self):
        cyl = Cylinder(2, 3, Pose((5.6, 0, 0.2)))
        self.assertEqual(classify_collision(self.cone, cyl), "overlapping")
        self.verify_curve_points(self.cone, cyl)

    def test_cylinder_inside_cone(self):
        cyl = Cylinder(0.5, 2, Pose((0, 0, 2)))
        self.assertEqual(classify_collision(self.cone, cyl), "cylinder_inside_cone")
        self.assertEqual(intersection_curves(self.cone, cyl), [])

    def test_cone_inside_cylinder(self):
        cyl = Cylinder(5, 12, Pose((0, 0, -1)))
        self.assertEqual(classify_collision(self.cone, cyl), "cone_inside_cylinder")
        self.assertEqual(intersection_curves(self.cone, cyl), [])

    def test_common_rigid_transform(self):
        common = Pose((3, -4, 2), (0, 0, 35))
        cone = Cone(4, 10, common)
        cyl = Cylinder(2, 8, Pose(
            tuple(common.local_to_world((-4, 0, 4))), (0, 90, 35)
        ))
        self.assertEqual(classify_collision(cone, cyl), "overlapping")
        self.verify_curve_points(cone, cyl)

    def test_all_interface_presets(self):
        expected = ["overlapping", "overlapping", "separated", "touching",
                    "cylinder_inside_cone", "cone_inside_cylinder"]
        for (name, parameters), result in zip(PRESETS.items(), expected):
            with self.subTest(preset=name):
                cone = make_body(Cone, parameters[0])
                cyl = make_body(Cylinder, parameters[1])
                self.assertEqual(classify_collision(cone, cyl), result)

    def test_invalid_input_and_decimal_comma(self):
        for radius in ("-4", "0", "nan", "abc"):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                make_body(Cone, [radius, 10, 0, 0, 0, 0, 0, 0])
        cyl = make_body(Cylinder, ["2,5", "2", 0, 0, 4, 0, 0, 0])
        self.assertEqual(cyl.radius, 2.5)


if __name__ == "__main__":
    unittest.main()
