# Cone–Cylinder / Конус — Цилиндр
## Step 1: Mathematical model / Математическая модель

Requirements: Python 3.10+ and NumPy.

Open a terminal in the extracted folder, then run:

    python -m pip install -r requirements.txt
    python geometry.py
    python -m unittest -v

On Windows, if your Python command is `py`, substitute `py` for `python`.

Files:
- geometry.py — classes Cone, Cylinder and Pose; rigid transformations, point containment and surface checks.
- test_geometry.py — automated unit tests.
- requirements.txt — dependency.

Coordinate convention: a body’s base center is its position; its local axis is +Z.
The zero-height plane is its base. The cone apex is at z=height.
Angles are degrees; active rotations about fixed axes X, Y, Z in that order.
Positive angles follow the right-hand rule.

At this stage, containment is a test of a *point* against one solid. It is not yet a full test of two intersecting solids. Numeric tolerance is used to classify points near boundaries. Surface classification includes the lateral surface and finite end boundaries.

Next step: display both bodies in a 3D scene, followed by surface and solid intersection algorithms.
