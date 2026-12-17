"""Finite cone/cylinder solid-overlap tests, independent of surface drawing.

Uses analytic support points, the GJK convex distance algorithm, and
inward offsets to distinguish volume overlap from contact to a tolerance.
"""
from itertools import combinations
import numpy as np

from geometry import Cone, Cylinder, Pose, rotation_matrix


RUSSIAN_LABELS = {
    "separated": "Нет пересечения",
    "touching": "Касание (в пределах допуска)",
    "overlapping": "Пересечение тел",
    "cylinder_inside_cone": "Цилиндр внутри конуса",
    "cone_inside_cylinder": "Конус внутри цилиндра",
    "uncertain": "Пограничный случай: требуется уточнение",
}


def support(body, direction):
    """Farthest world-coordinate point of a body in the given direction."""
    d = np.asarray(direction, dtype=float) @ rotation_matrix(body.pose.angles)
    radial = np.hypot(d[..., 0], d[..., 1])
    unit_xy = np.divide(d[..., :2], radial[..., None],
                        out=np.zeros_like(d[..., :2]),
                        where=radial[..., None] > 0)
    xy = body.radius * unit_xy
    if isinstance(body, Cone):
        apex = body.height * d[..., 2] > body.radius * radial
        xy = np.where(apex[..., None], 0.0, xy)
        z = np.where(apex, body.height, 0.0)
    elif isinstance(body, Cylinder):
        z = np.where(d[..., 2] > 0, body.height, 0.0)
    else:
        raise TypeError("Only Cone and Cylinder are supported")
    return body.pose.local_to_world(np.concatenate((xy, z[..., None]), axis=-1))


def closest_simplex(points):
    """Find the nearest point to the origin in a small convex hull.

    Enumerate its faces (at most four vertices in 3D) and project onto
    each affine hull. Keep a projection only if its barycentric weights
    are nonnegative, i.e. inside the candidate face.
    """
    best_distance = np.inf
    best_point = None
    best_face = None
    for size in range(1, min(4, len(points)) + 1):
        for indexes in combinations(range(len(points)), size):
            face = points[list(indexes)]
            if size == 1:
                weights = np.array([1.0])
            else:
                edges = (face[1:] - face[0]).T
                coeff = np.linalg.lstsq(edges, -face[0], rcond=None)[0]
                weights = np.r_[1 - coeff.sum(), coeff]
                if np.any(weights < -1e-12):
                    continue
                weights = np.maximum(weights, 0)
                weights /= weights.sum()
            q = weights @ face
            d2 = float(q @ q)
            if d2 < best_distance:
                best_distance = d2
                best_point = q
                best_face = face[weights > 0]
    return best_point, best_face


def contact_test(body_a, body_b, tolerance, iterations=256):
    """Return True, False or None (unresolved at the requested tolerance)."""
    delta = np.asarray(body_b.pose.position) - np.asarray(body_a.pose.position)
    scale = max(body_a.radius, body_a.height, body_b.radius, body_b.height,
                float(np.linalg.norm(delta)))
    tol = tolerance / scale

    def difference_support(d):
        return (support(body_a, d) - support(body_b, -d)) / scale

    direction = delta / scale
    if np.linalg.norm(direction) < 1e-15:
        direction = np.array([1., 0., 0.])

    simplex = np.array([difference_support(direction)])
    q = simplex[0]
    lower = 0.0

    for _ in range(iterations):
        upper = float(np.linalg.norm(q))
        if upper <= tol:
            return True

        # A supporting plane gives a lower bound on distance to the origin.
        w = difference_support(-q / upper)
        lower = max(lower, float(q @ w) / upper, 0.0)
        if lower > tol:
            return False

        if upper - lower <= 1e-13:
            break
        if np.min(np.linalg.norm(simplex - w, axis=1)) <= 1e-14:
            break

        q, simplex = closest_simplex(np.vstack([simplex, w]))

    # Do not silently classify a numerically unresolved near-contact case.
    if np.linalg.norm(q) <= tol:
        return True
    if lower > tol:
        return False
    return None


def contains_body(outer, inner, tolerance, samples=4096):
    """Test containment using the outer body's supporting halfspaces.

    The angular sampling error has an explicit upper bound. Near its
    tolerance threshold, refine sampling and return None if unresolved.
    """
    rotation = rotation_matrix(outer.pose.angles)

    def supports_in_local(directions):
        directions = np.asarray(directions, dtype=float)
        directions_world = directions @ rotation.T
        points = outer.pose.world_to_local(support(inner, directions_world))
        return np.sum(points * directions, axis=-1)

    if supports_in_local([0, 0, -1]) > tolerance:
        return False
    if isinstance(outer, Cylinder):
        if supports_in_local([0, 0, 1]) > outer.height + tolerance:
            return False
        slope = 0.0
    else:
        slope = outer.radius / outer.height

    radial_bound = (
        np.linalg.norm(np.asarray(inner.pose.position) - outer.pose.position)
        + np.hypot(inner.radius, inner.height)
    )

    while samples <= 65536:
        theta = np.linspace(0, 2 * np.pi, samples, endpoint=False)
        normals = np.column_stack((np.cos(theta), np.sin(theta),
                                   np.full(samples, slope)))
        gap = float(np.max(supports_in_local(normals)) - outer.radius)
        # A maximum over radial directions lies between adjacent samples.
        # This is an upper bound on the gap missed by angular sampling.
        error = radial_bound * 2 * np.sin(np.pi / (2 * samples)) ** 2

        if gap > tolerance:
            return False
        if gap + error <= tolerance:
            return True
        samples *= 2

    return None


def inward_offset(body, margin):
    """Exact inner parallel body at a given Euclidean clearance."""
    position = body.pose.local_to_world((0, 0, margin))
    pose = Pose(tuple(position), body.pose.angles)

    if isinstance(body, Cylinder):
        r = body.radius - margin
        h = body.height - 2 * margin
    else:
        slope = body.radius / body.height
        r = body.radius - margin * (np.hypot(1, slope) + slope)
        h = r / slope

    if r <= 0 or h <= 0:
        return None
    return type(body)(r, h, pose)


def classify_collision(cone, cylinder, tolerance=None):
    """Classify two closed solids to a chosen numerical tolerance.

    Touching includes overlaps or gaps too small to resolve at the
    selected clearance. Containment has priority over touching.
    """
    if tolerance is None:
        tolerance = 1e-6 * max(cone.radius, cone.height,
                               cylinder.radius, cylinder.height)
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")

    contact = contact_test(cone, cylinder, tolerance)
    if contact is False:
        return "separated"
    if contact is None:
        return "uncertain"

    if contains_body(cone, cylinder, tolerance) is True:
        return "cylinder_inside_cone"
    if contains_body(cylinder, cone, tolerance) is True:
        return "cone_inside_cylinder"

    # A common point of the inward-offset solids demonstrates
    # positive-volume overlap of the original bodies.
    margin = 2 * tolerance
    smaller_cone = inward_offset(cone, margin)
    smaller_cylinder = inward_offset(cylinder, margin)
    if smaller_cone is None or smaller_cylinder is None:
        return "uncertain"

    interior = contact_test(smaller_cone, smaller_cylinder, tolerance / 10)
    if interior is True:
        return "overlapping"
    if interior is False:
        return "touching"
    return "uncertain"


def main():
    cone = Cone(4, 10)
    examples = [
        ("Crossing", Cylinder(2, 8, Pose((-4, 0, 4), (0, 90, 0)))),
        ("Separated", Cylinder(2, 8, Pose((20, 0, 0)))),
        ("Touching", Cylinder(2, 3, Pose((0, 0, 10)))),
        ("Contained", Cylinder(0.5, 2, Pose((0, 0, 2)))),
        ("Cone inside cylinder", Cylinder(5, 12, Pose((0, 0, -1)))),
    ]
    for name, cylinder in examples:
        status = classify_collision(cone, cylinder)
        print(f"{name}: {RUSSIAN_LABELS[status]}")


if __name__ == "__main__":
    main()
