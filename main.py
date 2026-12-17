"""Desktop application: geometric modeling of a cone and a cylinder."""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from geometry import Cone, Cylinder, Pose
from visualization import draw_body
from intersection import intersection_curves, draw_intersections
from collision import classify_collision, RUSSIAN_LABELS


# Each parameter set: radius, height, X, Y, Z, rotation X, Y, Z.
DEFAULT_CONE = (4, 10, 0, 0, 0, 0, 0, 0)
DEFAULT_CYLINDER = (2, 8, -4, 0, 4, 0, 90, 0)

PRESETS = {
    "Поперечное пересечение": (DEFAULT_CONE, DEFAULT_CYLINDER),
    "Наклонное пересечение": (
        (4, 10, 2, -1, 1, 18, 25, 30),
        (2, 8, -1, 0, 4, 25, 80, 10),
    ),
    "Нет пересечения": (DEFAULT_CONE, (2, 8, 12, 0, 0, 0, 0, 0)),
    "Касание вершины": (DEFAULT_CONE, (2, 3, 0, 0, 10, 0, 0, 0)),
    "Цилиндр внутри конуса": (DEFAULT_CONE, (0.5, 2, 0, 0, 2, 0, 0, 0)),
    "Конус внутри цилиндра": (DEFAULT_CONE, (5, 12, 0, 0, -1, 0, 0, 0)),
}
CUSTOM = "Пользовательские параметры"

CONE_COLOR = "#3987d8"
CYLINDER_COLOR = "#e3a34b"
CURVE_COLOR = "#dc2626"
BG = "#eaf0f6"
PANEL = "#ffffff"
INK = "#172b43"
MUTED = "#53657b"
BORDER = "#dbe3eb"

STATUS_COLORS = {
    "separated": ("#e0f3e8", "#17603d"),
    "touching": ("#fff2d6", "#855600"),
    "overlapping": ("#fce5e4", "#a52a23"),
    "cylinder_inside_cone": ("#e6effc", "#205da3"),
    "cone_inside_cylinder": ("#e6effc", "#205da3"),
    "uncertain": ("#fff2d6", "#855600"),
}


def make_body(body_type, values):
    """Convert the eight form values into one validated body."""
    if len(values) != 8:
        raise ValueError("Требуется восемь параметров тела.")
    numbers = tuple(float(str(value).strip().replace(",", ".")) for value in values)
    if not np.all(np.isfinite(numbers)):
        raise ValueError("Все параметры должны быть конечными числами.")
    if numbers[0] <= 0 or numbers[1] <= 0:
        raise ValueError("Радиус и высота должны быть больше нуля.")
    return body_type(numbers[0], numbers[1], Pose(numbers[2:5], numbers[5:8]))


def render_scene(ax, cone, cylinder, show_curves=True, show_grid=True,
                 view=(25, -55, 0), opaque=False):
    """Calculate the result and render both solids. Returns status and curves."""
    status = classify_collision(cone, cylinder)
    curves = [] if status == "separated" else intersection_curves(cone, cylinder)

    ax.clear()
    points = np.concatenate([
        draw_body(ax, cone, CONE_COLOR),
        draw_body(ax, cylinder, CYLINDER_COLOR),
    ])
    if opaque:
        for collection in ax.collections:
            collection.set_alpha(1.0)

    if show_curves:
        draw_intersections(ax, curves)

    low, high = points.min(axis=0), points.max(axis=0)
    center = low + (high - low) / 2
    half_range = np.ptp(points, axis=0).max() * 0.6
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.set_xlabel("X", color=MUTED)
    ax.set_ylabel("Y", color=MUTED)
    ax.set_zlabel("Z", color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(show_grid)
    ax.view_init(elev=view[0], azim=view[1], roll=view[2])

    legend = [
        Patch(color=CONE_COLOR, label="Конус"),
        Patch(color=CYLINDER_COLOR, label="Цилиндр"),
    ]
    if show_curves:
        legend.append(Line2D([0], [0], color=CURVE_COLOR, linewidth=2.7,
                              label="Линии пересечения"))
    ax.legend(handles=legend, loc="upper right", fontsize=9, framealpha=0.95)
    return status, curves


class BodyFields(ttk.LabelFrame):
    def __init__(self, parent, title, defaults):
        super().__init__(parent, text=title, style="Body.TLabelframe", padding=(10, 8))
        self.variables = [tk.StringVar(value=str(v)) for v in defaults]
        for column in range(3):
            self.columnconfigure(column, weight=1, uniform="field")

        self._heading("Размеры", 0)
        self._field("Радиус R", 0, 1, 0)
        self._field("Высота h", 1, 1, 1)
        self._heading("Положение основания", 2)
        for column, label in enumerate(("X", "Y", "Z")):
            self._field(label, column + 2, 3, column)
        self._heading("Углы поворота, °", 4)
        for column, label in enumerate(("Вокруг X", "Вокруг Y", "Вокруг Z")):
            self._field(label, column + 5, 5, column)

    def _heading(self, text, row):
        ttk.Label(self, text=text, style="Section.TLabel").grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(5, 2)
        )

    def _field(self, label, index, row, column):
        cell = ttk.Frame(self, style="Panel.TFrame")
        cell.grid(row=row, column=column, sticky="ew", padx=(0, 5), pady=(0, 3))
        cell.columnconfigure(0, weight=1)
        ttk.Label(cell, text=label, style="Field.TLabel").grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(cell, textvariable=self.variables[index], width=9)
        entry.grid(row=1, column=0, sticky="ew", pady=(2, 0))

    def values(self):
        return [v.get() for v in self.variables]

    def set_values(self, values):
        for variable, value in zip(self.variables, values):
            variable.set(str(value))


class Application:
    def __init__(self, root):
        self.root = root
        root.title("Геометрическое моделирование — Конус и цилиндр")
        root.geometry("1210x800")
        root.minsize(880, 610)
        root.configure(bg=BG)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self.configure_styles()
        self.make_header()
        self.build_workspace()
        self.root.bind("<Return>", lambda event: self.update_scene())
        self.update_scene()

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=PANEL, foreground=INK, font=("Segoe UI", 10))
        style.configure("Section.TLabel", foreground=INK, font=("Segoe UI", 9, "bold"))
        style.configure("Field.TLabel", foreground=MUTED, font=("Segoe UI", 9))
        style.configure("TEntry", padding=4, fieldbackground="#f8fafc", foreground=INK)
        style.configure("TCombobox", padding=4, foreground=INK)
        style.configure("Body.TLabelframe", background=PANEL, bordercolor=BORDER)
        style.configure("Body.TLabelframe.Label", background=PANEL, foreground=INK,
                        font=("Segoe UI", 11, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("Accent.TButton", background="#2369ac", foreground="white",
                        font=("Segoe UI", 10, "bold"), padding=8)
        style.map("Accent.TButton", background=[("active", "#1a5590")],
                  foreground=[("disabled", "#d4dde6"), ("!disabled", "white")])
        style.configure("TCheckbutton", background=PANEL, foreground=INK,
                        font=("Segoe UI", 9))
        style.map("TCheckbutton", background=[("active", PANEL)])

    def make_header(self):
        header = tk.Frame(self.root, bg=INK, padx=20, pady=14)
        header.grid(row=0, column=0, sticky="ew")
        tk.Label(header, text="Конус и цилиндр", font=("Segoe UI", 19, "bold"),
                 bg=INK, fg="white").pack(side="left")
        tk.Label(header, text="Геометрическое моделирование", font=("Segoe UI", 10),
                 bg=INK, fg="#c3d5e8").pack(side="right", padx=(12, 0))

    def build_workspace(self):
        workspace = ttk.Frame(self.root, padding=12)
        workspace.grid(row=1, column=0, sticky="nsew")
        workspace.columnconfigure(1, weight=1)
        workspace.rowconfigure(0, weight=1)

        # A scrollable parameter panel remains usable on smaller screens.
        sidebar = ttk.Frame(workspace, style="Panel.TFrame")
        sidebar.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        sidebar.rowconfigure(0, weight=1)
        sidebar.columnconfigure(0, weight=1)
        scroll_canvas = tk.Canvas(sidebar, width=320, bg=PANEL, borderwidth=0,
                                  highlightthickness=0)
        scroll_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(sidebar, orient="vertical", command=scroll_canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        scroll_canvas.configure(yscrollcommand=scrollbar.set)

        controls = ttk.Frame(scroll_canvas, style="Panel.TFrame", padding=12)
        window_id = scroll_canvas.create_window((0, 0), window=controls, anchor="nw")
        controls.bind("<Configure>", lambda e: scroll_canvas.configure(
            scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda e: scroll_canvas.itemconfigure(
            window_id, width=e.width))

        ttk.Label(controls, text="Параметры тел", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(0, 9))
        ttk.Label(controls, text="Пример конфигурации", style="Field.TLabel").pack(anchor="w")
        self.preset_var = tk.StringVar(value=next(iter(PRESETS)))
        combo = ttk.Combobox(controls, textvariable=self.preset_var,
                             values=[*PRESETS, CUSTOM], state="readonly")
        combo.pack(fill="x", pady=(4, 10))
        combo.bind("<<ComboboxSelected>>", self.select_preset)

        self.cone_fields = BodyFields(controls, "Конус", DEFAULT_CONE)
        self.cone_fields.pack(fill="x", pady=(0, 8))
        self.cylinder_fields = BodyFields(controls, "Цилиндр", DEFAULT_CYLINDER)
        self.cylinder_fields.pack(fill="x", pady=(0, 8))

        ttk.Button(controls, text="Вычислить и обновить", style="Accent.TButton",
                   command=self.update_scene).pack(fill="x", pady=(3, 5))

        self.show_curves = tk.BooleanVar(value=True)
        self.show_grid = tk.BooleanVar(value=True)
        self.opaque = tk.BooleanVar(value=False)

        for text, variable in [
            ("Линии пересечения", self.show_curves),
            ("Координатная сетка", self.show_grid),
            ("Непрозрачные тела", self.opaque),
        ]:
            ttk.Checkbutton(controls, text=text, variable=variable,
                            command=self.update_scene).pack(anchor="w", pady=2)

        # Large plot area with status and explicit viewing controls.
        content = ttk.Frame(workspace, style="Panel.TFrame", padding=12)
        content.grid(row=0, column=1, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(2, weight=1)

        status = ttk.Frame(content, style="Panel.TFrame")
        status.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        status.columnconfigure(0, weight=1)
        ttk.Label(status, text="Результат", style="Field.TLabel").grid(row=0, column=0, sticky="w")
        self.status_label = tk.Label(status, text="Расчёт...", font=("Segoe UI", 12, "bold"),
                                     anchor="w", padx=12, pady=7, bg="#e6effc", fg=INK)
        self.status_label.grid(row=1, column=0, sticky="ew", pady=(3, 4))
        self.detail_label = ttk.Label(status, text="", foreground=MUTED,
                                      wraplength=520, justify="left")
        self.detail_label.grid(row=2, column=0, sticky="w")
        status.bind("<Configure>", lambda e: self.detail_label.configure(
            wraplength=max(200, e.width - 10)))

        view_bar = ttk.Frame(content, style="Panel.TFrame")
        view_bar.grid(row=1, column=0, sticky="ew")
        ttk.Label(view_bar, text="Вид:", style="Section.TLabel").pack(side="left", padx=(0, 5))
        for title, angles in [
            ("3D", (25, -55, 0)), ("Сверху", (90, -90, 0)),
            ("Спереди", (0, -90, 0)), ("Сбоку", (0, 0, 0)),
        ]:
            ttk.Button(view_bar, text=title, command=lambda a=angles: self.set_view(a)).pack(
                side="left", padx=2)

        figure = Figure(figsize=(7, 5), dpi=100, facecolor=PANEL)
        figure.subplots_adjust(left=0.015, right=0.985, top=0.98, bottom=0.04)
        self.ax = figure.add_subplot(111, projection="3d")
        self.ax.view_init(elev=25, azim=-55, roll=0)
        self.canvas = FigureCanvasTkAgg(figure, master=content)
        self.canvas.get_tk_widget().grid(row=2, column=0, sticky="nsew")
        toolbar_frame = ttk.Frame(content, style="Panel.TFrame")
        toolbar_frame.grid(row=3, column=0, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="left", fill="x")
        ttk.Label(content, text="Перетаскивайте мышью для вращения сцены.",
                  style="Field.TLabel").grid(row=4, column=0, sticky="w", pady=(4, 0))

    def select_preset(self, event=None):
        preset = PRESETS.get(self.preset_var.get())
        if preset:
            self.cone_fields.set_values(preset[0])
            self.cylinder_fields.set_values(preset[1])
            self.set_view((25, -55, 0))
            self.update_scene(keep_preset=True)

    def set_view(self, angles):
        self.ax.view_init(elev=angles[0], azim=angles[1], roll=angles[2])
        self.canvas.draw_idle()

    def update_scene(self, keep_preset=False):
        try:
            cone_values = self.cone_fields.values()
            cylinder_values = self.cylinder_fields.values()
            cone = make_body(Cone, cone_values)
            cylinder = make_body(Cylinder, cylinder_values)

            if not keep_preset:
                chosen = PRESETS.get(self.preset_var.get())
                values = tuple(float(str(v).replace(",", ".")) for v in cone_values)
                values2 = tuple(float(str(v).replace(",", ".")) for v in cylinder_values)
                if chosen is None or chosen != (values, values2):
                    self.preset_var.set(CUSTOM)

            view = (self.ax.elev, self.ax.azim, self.ax.roll)
            status, curves = render_scene(
                self.ax, cone, cylinder, self.show_curves.get(),
                self.show_grid.get(), view, self.opaque.get(),
            )
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
            self.status_label.configure(text="Ошибка параметров", bg="#fce5e4", fg="#a52a23")
            self.detail_label.configure(text=f"Проверьте введённые значения. {error}")
            return

        bg, fg = STATUS_COLORS[status]
        self.status_label.configure(text=RUSSIAN_LABELS[status], bg=bg, fg=fg)
        point_count = sum(len(curve) for curve in curves)
        if status == "separated":
            details = "Общие точки тел не обнаружены."
        elif status == "touching":
            details = "При касании отдельная линия пересечения может отсутствовать."
        elif status in ("cylinder_inside_cone", "cone_inside_cylinder"):
            details = "Одно тело находится внутри другого; границы могут не пересекаться."
        elif status == "uncertain":
            details = "Численный допуск не позволяет однозначно определить результат."
        elif point_count:
            details = f"Рассчитано точек линий пересечения: {point_count}."
        else:
            details = "Тела пересекаются; контур не найден на текущей сетке."

        self.detail_label.configure(text=details)
        self.canvas.draw_idle()


def main():
    root = tk.Tk()
    Application(root)
    root.mainloop()


if __name__ == "__main__":
    main()
