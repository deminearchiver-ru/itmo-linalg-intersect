"""Вариант 5. Прямая и плоскость в пространстве: пересечение траектории дрона."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

Vec3 = tuple[float, float, float]


# --- 1. Векторная алгебра (с нуля, без np.linalg / np.dot / np.cross) ---


def add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Vec3, k: float) -> Vec3:
    return (a[0] * k, a[1] * k, a[2] * k)


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def triple(a: Vec3, b: Vec3, c: Vec3) -> float:
    return dot(a, cross(b, c))


def norm(a: Vec3) -> float:
    return math.sqrt(dot(a, a))


# --- 2. Геометрия прямой и плоскости в пространстве ---


def point_on_line(m0: Vec3, s: Vec3, t: float) -> Vec3:
    return add(m0, scale(s, t))


def signed_distance(point: Vec3, k: Vec3, n: Vec3) -> float:
    return dot(n, sub(point, k)) / norm(n)


def intersect_line_plane(
    m0: Vec3, s: Vec3, k: Vec3, n: Vec3, eps: float = 1e-9
) -> tuple[str, float | None, Vec3 | None]:
    denom = dot(s, n)
    offset = dot(n, sub(m0, k))
    if abs(denom) / (norm(s) * norm(n)) < eps:
        kind = "lies_in_plane" if abs(offset) / norm(n) < eps else "parallel"
        return (kind, None, None)
    t = -offset / denom
    return ("intersect", t, point_on_line(m0, s, t))


def verify_point(p: Vec3, m0: Vec3, s: Vec3, k: Vec3, n: Vec3) -> tuple[float, float]:
    return (abs(dot(n, sub(p, k))), norm(cross(sub(p, m0), s)) / norm(s))


def plane_basis(n: Vec3) -> tuple[Vec3, Vec3]:
    ref: Vec3 = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 * norm(n) else (1.0, 0.0, 0.0)
    u = cross(n, ref)
    u = scale(u, 1.0 / norm(u))
    v = cross(n, u)
    return (u, scale(v, 1.0 / norm(v)))


def plane_grid(center: Vec3, n: Vec3, size: float) -> tuple[np.ndarray, ...]:
    u, v = plane_basis(n)
    uu, vv = np.meshgrid(np.linspace(-size, size, 2), np.linspace(-size, size, 2))
    return tuple(center[i] + uu * u[i] + vv * v[i] for i in range(3))


# --- 3. Вывод расчётов и визуализация ---


def fmt_pt(p: Vec3) -> str:
    return f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"


def analyze_plane(title: str, m0: Vec3, s: Vec3, k: Vec3, n: Vec3) -> Vec3:
    status, t, p = intersect_line_plane(m0, s, k, n)
    delta = signed_distance(m0, k, n)
    side = "со стороны n (δ > 0)" if delta > 0 else "против n (δ < 0)"
    print(f"\n=== {title} ===")
    print(f"n·KM0 = {dot(n, sub(m0, k)):.3f},  s·n = {dot(s, n):.3f}")
    print(f"δ(M0, Π) = {delta:+.4f},  ρ(M0, Π) = {abs(delta):.4f} — {side}")
    assert status == "intersect" and t is not None and p is not None
    p_err, l_err = verify_point(p, m0, s, k, n)
    tag = "впереди (t > 0)" if t > 0 else "позади (t < 0)"
    print(f"t* = {t:.4f} [{tag}],  P* = {fmt_pt(p)}")
    print(f"Проверка: |n·KP*| = {p_err:.2e},  ρ(P*, l) = {l_err:.2e}")
    return p


def seg3d(
    ax: plt.Axes, a: Vec3, b: Vec3, col: str, ls: str, lw: float, lbl: str
) -> None:
    ax.plot(
        [a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=col, ls=ls, lw=lw, label=lbl
    )


def setup_3d(
    ax: plt.Axes, lims: tuple[tuple[float, float], ...], view: tuple[int, int]
) -> None:
    ax.set(xlabel="X", ylabel="Y", zlabel="Z", xlim=lims[0], ylim=lims[1], zlim=lims[2])
    ax.view_init(elev=view[0], azim=view[1])


def plot_scene_3d(m0: Vec3, s: Vec3, p1: Vec3, p2: Vec3, out: Path) -> None:
    k1, n1 = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    k2, n2 = (1.0, 1.0, 1.0), (1.0, -1.0, 0.0)
    fig = plt.figure(figsize=(8.6, 6.2), dpi=240)
    ax = fig.add_subplot(111, projection="3d")
    box = {"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78}

    for c, nv, sz, fc, ec, al in (
        ((-2.5, -0.5, 3.0), n1, 6.2, "#4C78A8", "#355C8A", 0.25),
        ((1.0, 1.0, 2.5), n2, 5.5, "#E45756", "#B23A3A", 0.22),
    ):
        g = plane_grid(c, nv, sz)
        ax.plot_surface(*g, color=fc, alpha=al, edgecolor=ec, lw=0.6)

    p_back, p_fwd = point_on_line(m0, s, -3.5), point_on_line(m0, s, 2.1)
    seg3d(ax, p_back, m0, "#222", "--", 1.8, "Прямая $l$ назад ($t < 0$)")
    seg3d(ax, m0, p_fwd, "#111", "-", 2.4, "Курс дрона ($t \\geq 0$)")

    for orig, vec, col, lbl in (
        (m0, s, "#2E7D32", r"Вектор $\vec{s} = \{2, 1, -1\}$"),
        (k1, scale(n1, 1.5), "#1F4E79", r"Нормаль $\vec{n}$ ($\Pi_1$)"),
        (k2, scale(n2, 1.8), "#C62828", r"Нормаль $\vec{n}'$ ($\Pi_2$)"),
    ):
        ax.quiver(*orig, *vec, color=col, lw=1.9, arrow_length_ratio=0.19, label=lbl)

    for pt, off, txt, col in (
        (m0, (-0.4, 0.3, 0.85), "$M_0(1, 2, 3)$", "#1B5E20"),
        (p1, (0.2, 0.4, 1.05), "$P_1(-5, -1, 6)$\n($t_1 = -3$)", "#1F4E79"),
        (p2, (0.3, 0.2, 0.95), "$P_2(3, 3, 2)$\n($t_2 = 1$)", "#B71C1C"),
    ):
        ax.scatter(*pt, color=col, s=60, depthshade=False)
        ax.text(*add(pt, off), txt, fontsize=9, fontweight="bold", color=col, bbox=box)

    setup_3d(ax, ((-7.5, 6.5), (-5.5, 6.5), (-2.5, 8.8)), (23, -36))
    title = r"Траектория дрона и плоскости $\Pi_1\ (x+y+z=0)$, $\Pi_2\ (x-y=0)$"
    ax.set_title(title, fontsize=11, pad=10)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out, dpi=240)


def plot_vary_s(m0: Vec3, k1: Vec3, n1: Vec3, out: Path) -> None:
    fig = plt.figure(figsize=(11.4, 5.2), dpi=240)
    ax3d, ax2d = fig.add_subplot(121, projection="3d"), fig.add_subplot(122)

    g = plane_grid((0.0, 0.0, 0.0), n1, 9.5)
    ax3d.plot_surface(*g, color="#4C78A8", alpha=0.22, edgecolor="#355C8A", lw=0.5)
    ax3d.scatter(*m0, color="#111", s=50, depthshade=False)
    ax3d.text(*add(m0, (0.5, 0.4, 1.0)), "$M_0$", fontsize=9.5, fontweight="bold")

    cases = [
        (-1.0, "#1F4E79", "-", (-3.4, 1.5), "$s_z = -1$ (исх., $t_1 = -3$)"),
        (-2.0, "#5B9BD5", "-", (-3.4, 1.5), "$s_z = -2$ ($t_1 = -6$)"),
        (-3.0, "#D32F2F", "--", (-2.6, 2.8), "$s_z = -3$ (параллельна $\\Pi_1$)"),
        (-5.0, "#E67E22", "-", (-1.1, 3.3), "$s_z = -5$ (впереди, $t_1 = +3$)"),
    ]
    for sz, col, ls, (ta, tb), lbl in cases:
        sv: Vec3 = (2.0, 1.0, sz)
        pa, pb = point_on_line(m0, sv, ta), point_on_line(m0, sv, tb)
        seg3d(ax3d, pa, pb, col, ls, 2.0, lbl)
        st, _, ph = intersect_line_plane(m0, sv, k1, n1)
        if st == "intersect" and ph is not None and abs(ph[0]) <= 8.5:
            ax3d.scatter(*ph, color=col, s=48, depthshade=False)

    setup_3d(ax3d, ((-8.5, 8.5), (-6.0, 7.5), (-13.5, 10.5)), (20, -46))
    ax3d.set_title(
        r"Изменение траектории при варьировании $s_z$", fontsize=10.5, pad=26
    )
    leg_kw = {"loc": "upper center", "bbox_to_anchor": (0.5, 1.09), "ncol": 2}
    ax3d.legend(**leg_kw, fontsize=7.6, framealpha=0.95)

    sl, sr = np.linspace(-6.0, -3.15, 200), np.linspace(-2.85, 0.0, 200)
    ax2d.plot(sl, -6.0 / (3.0 + sl), "#E67E22", lw=2.0, label="$t_1 > 0$ (впереди)")
    ax2d.plot(sr, -6.0 / (3.0 + sr), "#1F4E79", lw=2.0, label="$t_1 < 0$ (позади)")
    ax2d.axvline(-3.0, color="#D32F2F", ls="--", lw=1.5, label="Граничное $s_z^* = -3$")
    ax2d.axvspan(-3.25, -2.75, color="#D32F2F", alpha=0.12, label="Зона неустойчивости")
    ax2d.axhline(0.0, color="#666", lw=0.9)

    pts_sz = [-5.0, -4.0, -2.0, -1.0]
    ax2d.scatter(pts_sz, [-6.0 / (3.0 + v) for v in pts_sz], c="#111", s=34, zorder=5)
    ann_kw = {"xy": (-1.0, -3.0), "xytext": (-1.65, -8.8), "fontsize": 8.5}
    ax2d.annotate("исходная\n$(-1, -3)$", **ann_kw, arrowprops={"arrowstyle": "->"})
    ax2d.set_xlim(-6.0, 0.0)
    ax2d.set_ylim(-14.0, 14.0)
    ax2d.set_xlabel(r"Компонента $s_z$ вектора $\vec{s} = \{2, 1, s_z\}$")
    ax2d.set_ylabel(r"Параметр пересечения $t_1(s_z)$")
    ax2d.set_title(r"Зависимость $t_1(s_z) = -6 / (3 + s_z)$", fontsize=10.5)
    ax2d.grid(True, ls=":", alpha=0.6)
    ax2d.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out, dpi=240)


def main() -> None:
    m0, s = (1.0, 2.0, 3.0), (2.0, 1.0, -1.0)
    k1, n1 = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    k2, n2 = (1.0, 1.0, 1.0), (1.0, -1.0, 0.0)

    print(f"Прямая l: M0 = {fmt_pt(m0)},  s = {{2, 1, -1}},  |s| = {norm(s):.4f}")
    p1 = analyze_plane("Плоскость Π1: x + y + z = 0", m0, s, k1, n1)
    p2 = analyze_plane("Плоскость Π2: x − y = 0", m0, s, k2, n2)

    print("\n=== Варьирование sz для s = {2, 1, sz} относительно Π1 ===")
    for sz in (-1.0, -2.0, -2.5, -3.0, -4.0, -5.0):
        sv: Vec3 = (2.0, 1.0, sz)
        st, tv, pv = intersect_line_plane(m0, sv, k1, n1)
        sn = dot(sv, n1)
        if st == "intersect" and tv is not None and pv is not None:
            print(
                f"sz = {sz:+.1f} | s·n = {sn:+.1f} | t1 = {tv:+6.2f} | P1 = {fmt_pt(pv)}"
            )
        else:
            u1, v1 = plane_basis(n1)
            tp = triple(sv, u1, v1)
            print(f"sz = {sz:+.1f} | s·n = {sn:+.1f} | {st} (s·u1·v1 = {tp:.2e})")

    _, tn, pn = intersect_line_plane(m0, (2.0, 1.0, -2.999), k1, n1)
    assert tn is not None and pn is not None
    dist = norm(sub(pn, m0))
    print(f"\nЧувствительность (sz = -2.999): t1 = {tn:.1f}, |M0P1| = {dist:.1f}")

    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(exist_ok=True)
    plot_scene_3d(m0, s, p1, p2, out_dir / "scene_3d.png")
    plot_vary_s(m0, k1, n1, out_dir / "vary_s.png")
    print(f"\nГрафики сохранены в {out_dir}/")
    plt.show() if "--show" in sys.argv else plt.close("all")


if __name__ == "__main__":
    main()
