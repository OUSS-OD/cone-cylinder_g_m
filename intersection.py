"""Stage 3: sampled intersection curves on the cone's closed boundary.

Method: marching squares in the two parameter domains of the cone.
Grid-edge roots are refined by bisection. This is a numerical method:
very small features and tangential contact may need special handling.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from contourpy import contour_generator

from geometry import Cone, Cylinder, Pose
from visualization import draw_body


def cylinder_residual(cylinder, world_points):
    """Negative inside, zero on boundary, positive outside the finite cylinder."""
    p = cylinder.pose.world_to_local(world_points)
    r = np.hypot(p[..., 0], p[..., 1])
    z = p[..., 2]
    return np.maximum.reduce((r - cylinder.radius, -z, z - cylinder.height))


def cone_surface(cone, theta, t, patch):
    """Map two parameters to a point on the side or base of a cone."""
    if patch == "side":
        z = cone.height * t
        r = cone.radius * (1 - t)
    elif patch == "base":
        r = cone.radius * t
        z = np.zeros_like(t)
    else:
        raise ValueError("Unknown patch")
    local = np.stack((r * np.cos(theta), r * np.sin(theta), z), axis=-1)
    return cone.pose.local_to_world(local)


def refine_roots(uv, u_grid, v_grid, residual):
    """Refine contour vertices on their original grid edges by bisection."""
    du = u_grid[1] - u_grid[0]
    dv = v_grid[1] - v_grid[0]
    u, v = uv.T
    nearest_u = np.clip(np.round(u / du), 0, len(u_grid) - 1).astype(int)
    nearest_v = np.clip(np.round(v / dv), 0, len(v_grid) - 1).astype(int)
    fixed_u = np.isclose(u, u_grid[nearest_u], atol=1e-10, rtol=0)
    fixed_v = np.isclose(v, v_grid[nearest_v], atol=1e-10, rtol=0)

    iu = np.clip(np.floor(u / du).astype(int), 0, len(u_grid) - 2)
    iv = np.clip(np.floor(v / dv).astype(int), 0, len(v_grid) - 2)
    a, b = uv.copy(), uv.copy()

    # Each marching-squares vertex is on a vertical or horizontal grid edge.
    vertical = fixed_u & ~fixed_v
    horizontal = fixed_v & ~fixed_u
    a[vertical, 0] = b[vertical, 0] = u_grid[nearest_u[vertical]]
    a[vertical, 1] = v_grid[iv[vertical]]
    b[vertical, 1] = v_grid[iv[vertical] + 1]
    a[horizontal, 1] = b[horizontal, 1] = v_grid[nearest_v[horizontal]]
    a[horizontal, 0] = u_grid[iu[horizontal]]
    b[horizontal, 0] = u_grid[iu[horizontal] + 1]

    fa, fb = residual(a), residual(b)
    bracket = ((fa <= 0) & (fb >= 0)) | ((fa >= 0) & (fb <= 0))

    # Preserve a root already at an endpoint.
    b[fa == 0] = a[fa == 0]
    a[fb == 0] = b[fb == 0]

    for _ in range(24):
        m = (a + b) / 2
        fm = residual(m)
        same_sign = np.signbit(fa) == np.signbit(fm)
        a = np.where(same_sign[:, None], m, a)
        fa = np.where(same_sign, fm, fa)
        b = np.where(same_sign[:, None], b, m)

    return np.where(bracket[:, None], (a + b) / 2, uv)


def intersection_curves(cone, cylinder, angular_samples=361, radial_samples=181):
    """Return a list of world-coordinate polylines approximating the curves.

    The base and lateral surface of the cone are both examined, against
    the complete finite-cylinder boundary including both circular caps.
    A curve crossing the periodic angular seam may be split into parts.
    """
    if angular_samples < 8 or radial_samples < 4:
        raise ValueError("Increase the number of grid samples")

    theta = np.linspace(0, 2 * np.pi, angular_samples)
    t = np.linspace(0, 1, radial_samples)
    theta_grid, t_grid = np.meshgrid(theta, t)
    curves = []

    for patch in ("side", "base"):
        def residual(uv):
            return cylinder_residual(
                cylinder, cone_surface(cone, uv[..., 0], uv[..., 1], patch)
            )

        field = cylinder_residual(
            cylinder, cone_surface(cone, theta_grid, t_grid, patch)
        )

        # Extract the zero equal-value lines in the parameter domain.
        generator = contour_generator(x=theta, y=t, z=field, name="serial")
        for uv in generator.lines(0.0):
            if len(uv) < 2:
                continue
            uv = refine_roots(uv, theta, t, residual)
            points = cone_surface(cone, uv[:, 0], uv[:, 1], patch)
            # Ignore a degenerate polyline collapsed onto the apex or base center.
            if np.linalg.norm(np.diff(points, axis=0), axis=1).sum() > 1e-10:
                curves.append(points)

    return curves


def draw_intersections(ax, curves):
    for points in curves:
        ax.plot(points[:, 0], points[:, 1], points[:, 2],
                color="#dc2626", linewidth=2.7, zorder=20)


def main():
    cone = Cone(radius=4, height=10)
    cylinder = Cylinder(
        radius=2,
        height=8,
        pose=Pose(position=(-4, 0, 4), angles=(0, 90, 0)),
    )

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    points = np.concatenate([
        draw_body(ax, cone, "#4688d7"),
        draw_body(ax, cylinder, "#e29c3e"),
    ])

    curves = intersection_curves(cone, cylinder)
    draw_intersections(ax, curves)

    center = (points.min(axis=0) + points.max(axis=0)) / 2
    half_range = np.ptp(points, axis=0).max() * 0.6
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1, 1, 1))

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Линии пересечения конуса и цилиндра")
    ax.view_init(elev=25, azim=-55)
    ax.legend(handles=[
        Patch(color="#4688d7", label="Конус"),
        Patch(color="#e29c3e", label="Цилиндр"),
        Line2D([0], [0], color="#dc2626", linewidth=2.7, label="Линии пересечения"),
    ])

    if curves:
        count = sum(len(curve) for curve in curves)
        print(f"Intersection curves calculated: {count} points")
    else:
        print("No intersection curves sampled. This alone does not rule out solid overlap.")

    plt.show()


if __name__ == "__main__":
    main()
