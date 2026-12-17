"""Step 1: mathematical models of finite, closed cones and cylinders.

Coordinates: base center at (0, 0, 0), local axis +Z.
Angles in degrees: active rotations about fixed X, Y, Z axes, in that order.
All lengths use the same arbitrary unit.
"""
from dataclasses import dataclass, field
import math
import numpy as np


def vector3(value, name):
    """Validate a finite vector and store it as an immutable tuple."""
    values = np.asarray(value, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain three finite numbers")
    return tuple(float(v) for v in values)


def points3(value):
    """Accept one point (3,) or an array of points (..., 3)."""
    values = np.asarray(value, dtype=float)
    if values.ndim == 0 or values.shape[-1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("Points must have shape (..., 3) and be finite")
    return values


def rotation_matrix(angles):
    """Return M = Rz @ Ry @ Rx for angles (alpha, beta, gamma) in degrees."""
    a, b, c = np.deg2rad(vector3(angles, "angles"))
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rz @ ry @ rx


@dataclass(frozen=True)
class Pose:
    """Independent position and orientation of a geometric body."""
    position: tuple = (0.0, 0.0, 0.0)
    angles: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "position", vector3(self.position, "position"))
        object.__setattr__(self, "angles", vector3(self.angles, "angles"))

    def local_to_world(self, point):
        # Row-vector representation of M p + T.
        return points3(point) @ rotation_matrix(self.angles).T + self.position

    def world_to_local(self, point):
        # M is orthogonal, so M inverse = M transpose.
        return (points3(point) - self.position) @ rotation_matrix(self.angles)


@dataclass(frozen=True)
class Body:
    radius: float
    height: float
    pose: Pose = field(default_factory=Pose)

    def __post_init__(self):
        for name in ("radius", "height"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
            object.__setattr__(self, name, value)
        if not isinstance(self.pose, Pose):
            raise TypeError("pose must be a Pose")

    def radial_limit(self, z):
        raise NotImplementedError

    def _local_values(self, world_points):
        local = self.pose.world_to_local(world_points)
        radial_distance = np.hypot(local[..., 0], local[..., 1])
        return radial_distance, local[..., 2]

    def _tolerance(self, tolerance):
        # Scale the default tolerance by body size, avoiding fixed unit assumptions.
        tol = 1e-9 * max(self.radius, self.height) if tolerance is None else float(tolerance)
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        return tol

    def contains(self, world_points, tolerance=None):
        """True for every point inside or on the closed solid, within tolerance."""
        tol = self._tolerance(tolerance)
        r, z = self._local_values(world_points)
        limit = self.radial_limit(np.clip(z, 0, self.height))
        return (z >= -tol) & (z <= self.height + tol) & (r <= limit + tol)

    def on_surface(self, world_points, tolerance=None):
        """True for points on the side or end boundary, within tolerance."""
        tol = self._tolerance(tolerance)
        r, z = self._local_values(world_points)
        limit = self.radial_limit(np.clip(z, 0, self.height))
        within = (z >= -tol) & (z <= self.height + tol) & (r <= limit + tol)
        side = np.abs(r - limit) <= tol
        bottom = np.abs(z) <= tol
        top = np.abs(z - self.height) <= tol
        # For a cone the top is just the apex, not a disk.
        top = top & (r <= self.radial_limit(self.height) + tol)
        return within & (side | bottom | top)


@dataclass(frozen=True)
class Cone(Body):
    """Right circular cone with radius R at z=0 and apex at z=h."""

    def radial_limit(self, z):
        return self.radius * (1 - np.asarray(z) / self.height)


@dataclass(frozen=True)
class Cylinder(Body):
    """Right circular cylinder with closed circular end caps."""

    def radial_limit(self, z):
        return np.full_like(np.asarray(z, dtype=float), self.radius)


def demo():
    cone = Cone(4, 10)
    cylinder = Cylinder(2, 6, Pose(position=(3, 0, 0), angles=(0, 90, 0)))

    print("Cone: radius = 4, height = 10")
    print("Point (1, 0, 5) inside cone:", bool(cone.contains((1, 0, 5))))
    print("Point (3, 0, 5) inside cone:", bool(cone.contains((3, 0, 5))))
    print("Cone apex (0, 0, 10) on surface:", bool(cone.on_surface((0, 0, 10))))

    point = cylinder.pose.local_to_world((0, 0, 3))
    print("Cylinder local point (0, 0, 3) -> world:", np.round(point, 6))
    print("Point inside rotated cylinder:", bool(cylinder.contains(point)))


if __name__ == "__main__":
    demo()
