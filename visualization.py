import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from geometry import Cone, Cylinder, Pose


def draw_surface(ax, body, radius, theta, z, color):
    # Build points in the body's local coordinates.
    points = np.stack(
        (radius * np.cos(theta), radius * np.sin(theta), z),
        axis=-1,
    )

    # Transform the local points into the global coordinate system.
    points = body.pose.local_to_world(points)

    ax.plot_surface(
        points[..., 0], points[..., 1], points[..., 2],
        color=color, alpha=0.65, linewidth=0,
        rcount=points.shape[0], ccount=points.shape[1],
    )
    return points.reshape(-1, 3)


def draw_body(ax, body, color):
    theta, z = np.meshgrid(
        np.linspace(0, 2 * np.pi, 81),
        np.linspace(0, body.height, 31),
    )
    # Lateral surface.
    points = [draw_surface(ax, body, body.radial_limit(z), theta, z, color)]

    # Circular base and, for the cylinder, the upper cap.
    for height in (0, body.height):
        radius = float(body.radial_limit(height))
        if radius > 0:
            theta, r = np.meshgrid(
                np.linspace(0, 2 * np.pi, 81),
                np.linspace(0, radius, 10),
            )
            points.append(
                draw_surface(ax, body, r, theta, np.full_like(r, height), color)
            )
    return np.concatenate(points)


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

    # Equal coordinate scale, so the shapes are not distorted.
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    half_range = np.ptp(points, axis=0).max() * 0.6
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1, 1, 1))

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Конус и цилиндр")
    ax.view_init(elev=25, azim=-55)
    ax.legend(handles=[
        Patch(color="#4688d7", label="Конус"),
        Patch(color="#e29c3e", label="Цилиндр"),
    ])

    plt.show()


if __name__ == "__main__":
    main()
