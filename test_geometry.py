"""Unit tests for Step 1. Run: python -m unittest -v"""
import unittest
import numpy as np
from geometry import Cone, Cylinder, Pose, rotation_matrix


class GeometryTests(unittest.TestCase):
    def test_cone_inside(self):
        self.assertTrue(Cone(4, 10).contains((1, 0, 5)))

    def test_cone_outside(self):
        self.assertFalse(Cone(4, 10).contains((3, 0, 5)))

    def test_cone_boundary(self):
        cone = Cone(4, 10)
        for point in [(0, 0, 10), (2, 0, 5), (1, 0, 0)]:
            self.assertTrue(cone.on_surface(point))
        self.assertFalse(cone.on_surface((1, 0, 5)))
        self.assertFalse(cone.contains((0.1, 0, 10)))

    def test_cylinder_inside_outside(self):
        cylinder = Cylinder(2, 6)
        self.assertTrue(cylinder.contains((1, 1, 3)))
        self.assertFalse(cylinder.contains((3, 0, 3)))

    def test_closed_caps(self):
        cylinder = Cylinder(2, 6)
        for point in [(1, 0, 0), (1, 0, 6), (2, 0, 3)]:
            self.assertTrue(cylinder.on_surface(point))
        self.assertFalse(cylinder.on_surface((0, 0, 3)))

    def test_finite_height(self):
        for body in [Cone(2, 6), Cylinder(2, 6)]:
            self.assertFalse(body.contains((0, 0, -1)))
            self.assertFalse(body.contains((0, 0, 7)))

    def test_translation(self):
        body = Cone(4, 10, Pose(position=(10, 5, 2)))
        self.assertTrue(body.contains((11, 5, 7)))
        self.assertFalse(body.contains((1, 0, 5)))

    def test_rotation(self):
        body = Cylinder(2, 6, Pose(position=(3, 0, 0), angles=(0, 90, 0)))
        self.assertTrue(body.contains((6, 0, 0)))
        self.assertFalse(body.contains((3, 0, 3)))
        np.testing.assert_allclose(body.pose.local_to_world((0, 0, 3)), (6, 0, 0), atol=1e-12)

    def test_inverse_transform(self):
        pose = Pose((3, 7, -4), (30, 45, 70))
        points = np.array([[1, 2, 3], [0, 0, 0], [-2, 5, 1]])
        np.testing.assert_allclose(pose.world_to_local(pose.local_to_world(points)), points, atol=1e-12)

    def test_rotation_matrix(self):
        matrix = rotation_matrix((12, 45, 85))
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(matrix), 1.0)

    def test_vectorized_points(self):
        body = Cone(4, 10)
        np.testing.assert_array_equal(body.contains([[1, 0, 5], [3, 0, 5], [0, 0, 10]]), [True, False, True])

    def test_arbitrary_pose_preserves_membership_and_surface(self):
        pose = Pose((12, -3, 4), (25, 50, -67))
        for cls in (Cone, Cylinder):
            local = cls(4, 10)
            world = cls(4, 10, pose)
            points = np.array([[0, 0, 0], [2, 0, 5], [0, 0, 10], [4, 0, 5], [5, 0, 5]])
            transformed = pose.local_to_world(points)
            np.testing.assert_array_equal(world.contains(transformed), local.contains(points))
            np.testing.assert_array_equal(world.on_surface(transformed), local.on_surface(points))

    def test_invalid_input(self):
        for cls in (Cone, Cylinder):
            for r, h in [(0, 1), (1, -2), (float("nan"), 1), (1, float("inf"))]:
                with self.assertRaises(ValueError):
                    cls(r, h)
        with self.assertRaises(ValueError):
            Pose((1, 2))
        with self.assertRaises(ValueError):
            Cylinder(1, 1).contains((0, 0))
        with self.assertRaises(ValueError):
            Cylinder(1, 1).contains((0, 0, 0), tolerance=-1)


if __name__ == "__main__":
    unittest.main()
