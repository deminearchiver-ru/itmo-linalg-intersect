from __future__ import annotations

import math

import numpy as np

Vec3 = tuple[float, float, float]


# --- 1. Векторная алгебра ---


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
