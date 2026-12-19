#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NPEV chi(2) with magnetization — Route 2 (Mathematica notebook port).

Ported from NPEV_chi2_Magnetization_Route2_updated(2).nb.

Retained functionality:
  1. 80 named symmetry operations, descriptions, matrices, 34 preset groups.
  2. Group-name and user-specified-operation modes, custom operation matrices,
     group closure and validation, magnetization (axial vector) classification.
  3. NPEV invariant subspace of the 27-component rank-3 susceptibility without M.
  4. Route 2: 27x27 average mapping over K_M, numerical eigenpairs, exact
     magnetization-even/-odd tensor subspaces and their linear relationships.
  5. Optional intrinsic SHG symmetry chi_ijk = chi_ikj (off by default for SFG).
  6. Route 1 / zero-M consistency checks, full tensor/eigenvector tables.

Requirements: Python 3.10+, numpy, sympy.
  pip install numpy sympy

Example commands:
  python NPEV_chi2_Magnetization_Route2.py
  python NPEV_chi2_Magnetization_Route2.py --group D3h --M 0 0 1
  python NPEV_chi2_Magnetization_Route2.py --group C4v --M 1 0 0 --shg
  python NPEV_chi2_Magnetization_Route2.py --mode operations \\
    --operations E C2z 'σv(xz)' 'σv(yz)' --M 1 0 0
  python NPEV_chi2_Magnetization_Route2.py --list-ops
  python NPEV_chi2_Magnetization_Route2.py --list-groups
  python NPEV_chi2_Magnetization_Route2.py --full --export-md result.md \\
    --export-json result.json

The original Mathematica notebook used collapsible interactive output. This port
provides --list-ops, --list-groups, --full, --export-md and --export-json instead.
The eigenvector *basis* and numerical eigensystem ordering may differ from
Mathematica; the physical subspaces, allowed components and symmetry
relationships are basis-independent.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import sympy as sp


# ------------------------ Section 1: operation library ----------------------
I3 = sp.eye(3)
I27 = sp.eye(27)
XYZ = ("x", "y", "z")
MAX_GROUP_ORDER = 512  # safety guard if a user supplies non-finite generators


def _as_matrix(value: Any) -> sp.Matrix:
    """Convert a user-supplied matrix, preserving exact arithmetic."""
    m = sp.Matrix(value)
    if m.shape != (3, 3):
        raise ValueError(f"Expected a 3×3 matrix, got {m.shape}")
    return m.applyfunc(_exact_number)


def _exact_number(value: Any) -> sp.Expr:
    if isinstance(value, str):
        return sp.sympify(value, locals={"sqrt": sp.sqrt, "pi": sp.pi})
    if isinstance(value, (float, np.floating)):
        return sp.nsimplify(value, tolerance=1e-12)
    return sp.sympify(value)


def _canonical(value: sp.MatrixBase) -> sp.Matrix:
    """Canonicalize radicals after multiplying discrete symmetry matrices."""
    return sp.Matrix(value).applyfunc(lambda x: sp.expand(sp.trigsimp(x)))


def _array(value: Any) -> np.ndarray:
    if isinstance(value, sp.MatrixBase):
        return np.array(value.tolist(), dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


def sameQ(a: Any, b: Any, tol: float = 1e-10) -> bool:
    """Mathematica sameQ: compare vectors/matrices to 1e-10."""
    a1, b1 = _array(a), _array(b)
    return a1.shape == b1.shape and bool(np.max(np.abs(a1 - b1)) < tol)


def _key(matrix: Any) -> tuple[int, ...]:
    """A stable tolerant 3x3 matrix lookup key for finite point groups."""
    a = _array(matrix).ravel()
    return tuple(int(round(x * 1e10)) for x in a)


def A3(R: Any) -> sp.Matrix:
    """27×27 Cartesian rank-3 action R⊗R⊗R; i,j,k use row-major order."""
    r = _as_matrix(R)
    return sp.kronecker_product(r, r, r)


def dir(deg: int | float) -> sp.Matrix:  # noqa: A001 — original name
    """Unit direction in xy at an angle (degrees) measured from +x."""
    d = _exact_number(deg) * sp.pi / 180
    return sp.Matrix([sp.cos(d), sp.sin(d), 0]).applyfunc(sp.simplify)


def axisStr(v: Sequence[Any]) -> str:
    return ",".join(str(t) for t in v)


def rotation_matrix(angle: Any, axis: Sequence[Any]) -> sp.Matrix:
    """Right-handed active 3D rotation by `angle` about `axis`."""
    a = sp.Matrix(axis)
    a /= sp.sqrt(a.dot(a))
    c, s = sp.cos(angle), sp.sin(angle)
    K = sp.Matrix([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return _canonical(c * I3 + (1 - c) * (a * a.T) + s * K)


def reflection_matrix(normal: Sequence[Any]) -> sp.Matrix:
    n = sp.Matrix(normal)
    return _canonical(I3 - 2 * (n * n.T) / n.dot(n))


def c2name(d: int) -> str:
    return {0: "C2x", 90: "C2y", 45: "C2(x=y)", 135: "C2(x=-y)"}.get(d, f"C2'({d}°)")


def svname(d: int) -> str:
    return {0: "σv(xz)", 90: "σv(yz)", 45: "σd(x=y)", 135: "σd(x=-y)"}.get(d, f"σv({d}°)")


class SymmetryLibrary:
    """Mathematica opLibrary, in original insertion/first-name-wins order."""

    def __init__(self) -> None:
        self.operations: OrderedDict[str, sp.Matrix] = OrderedDict()
        self._by_key: dict[tuple[int, ...], str] = {}
        self._build()

    def addOp(self, name: str, R: Any, *, replace: bool = False) -> bool:
        m = _canonical(_as_matrix(R))
        if replace and name in self.operations:
            old = self.operations[name]
            self._by_key.pop(_key(old), None)
            self.operations[name] = m
            self._by_key[_key(m)] = name
            return True
        key = _key(m)
        if key in self._by_key:
            return False
        self.operations[name] = m
        self._by_key[key] = name
        return True

    def register_custom(self, name: str, R: Any) -> None:
        """Like notebook customOps: named aliases are permitted for existing R."""
        self.operations[name] = _canonical(_as_matrix(R))
        self._by_key.clear()
        for key_name, matrix in self.operations.items():
            self._by_key.setdefault(_key(matrix), key_name)

    def opName(self, R: Any) -> str:
        return self._by_key.get(_key(R), "unnamed")

    def libIndex(self, R: Any) -> int:
        name = self.opName(R)
        return list(self.operations).index(name) if name != "unnamed" else math.inf

    def canonical(self, R: Any) -> sp.Matrix:
        """Return the already-simplified library version if recognized."""
        name = self.opName(R)
        return self.operations[name] if name != "unnamed" else _canonical(sp.Matrix(R))

    def toMatrix(self, op: str | Sequence[Sequence[Any]] | sp.MatrixBase) -> sp.Matrix:
        if isinstance(op, str):
            if op not in self.operations:
                raise ValueError(f"Unknown operation {op!r}; use --list-ops for valid names")
            return self.operations[op]
        return _as_matrix(op)

    def _build(self) -> None:
        self.addOp("E", I3)
        self.addOp("i", -I3)
        # Proper rotations around z.
        for n in (2, 3, 4, 6, 12):
            for k in range(1, n):
                self.addOp(f"C{n}z" + ("" if k == 1 else f"^{k}"),
                           rotation_matrix(2 * sp.pi * k / n, (0, 0, 1)))
        angles = (0, 90, 45, 135, 30, 60, 120, 150, 15, 75, 105, 165)
        for d in angles:
            self.addOp(c2name(d), rotation_matrix(sp.pi, dir(d)))
        for d in angles:
            self.addOp(svname(d), reflection_matrix(dir(d + 90)))
        sh = reflection_matrix((0, 0, 1))
        self.addOp("σh(xy)", sh)
        # This follows the notebook's odd-k S_n expressions exactly.
        for n in (3, 4, 6, 12):
            for k in range(1, 2 * n, 2):
                self.addOp(f"S{n}z" + ("" if k == 1 else f"^{k}"),
                           sh * rotation_matrix(2 * sp.pi * k / n, (0, 0, 1)))
        body_diagonals = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
        for v in body_diagonals:
            for k in (1, 2):
                self.addOp(f"C3[{axisStr(v)}]" + ("" if k == 1 else "^2"),
                           rotation_matrix(2 * sp.pi * k / 3, v))
        self.addOp("C4x", rotation_matrix(sp.pi / 2, (1, 0, 0)))
        self.addOp("C4x^3", rotation_matrix(3 * sp.pi / 2, (1, 0, 0)))
        self.addOp("C4y", rotation_matrix(sp.pi / 2, (0, 1, 0)))
        self.addOp("C4y^3", rotation_matrix(3 * sp.pi / 2, (0, 1, 0)))
        edge_axes = ((1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1))
        for v in edge_axes:
            self.addOp(f"C2[{axisStr(v)}]", rotation_matrix(sp.pi, v))
        for v in edge_axes:
            self.addOp(f"σ[{axisStr(v)}]", reflection_matrix(v))
        for name, axis in (("x", (1, 0, 0)), ("y", (0, 1, 0))):
            normal = reflection_matrix(axis)
            self.addOp(f"S4{name}", normal * rotation_matrix(sp.pi / 2, axis))
            self.addOp(f"S4{name}^3", normal * rotation_matrix(3 * sp.pi / 2, axis))
        for v in body_diagonals:
            for k in (1, 2):
                self.addOp(f"S6[{axisStr(v)}]" + ("^5" if k == 1 else ""),
                           -rotation_matrix(2 * sp.pi * k / 3, v))


opLibrary = SymmetryLibrary()

# Generator strings copied from the Mathematica presetGroups association.
presetGroups: OrderedDict[str, list[str]] = OrderedDict([
    ("C1", ["E"]), ("Ci", ["i"]), ("Cs", ["σv(xz)"]),
    ("C2", ["C2z"]), ("C2v", ["C2z", "σv(xz)"]), ("C2h", ["C2z", "σh(xy)"]),
    ("C3", ["C3z"]), ("C3v", ["C3z", "σv(xz)"]),
    ("C3v'", ["C3z", "σv(yz)"]), ("C3h", ["C3z", "σh(xy)"]),
    ("C4", ["C4z"]), ("C4v", ["C4z", "σv(xz)"]),
    ("C4h", ["C4z", "σh(xy)"]), ("S4", ["S4z"]),
    ("C6", ["C6z"]), ("C6v", ["C6z", "σv(xz)"]),
    ("C6h", ["C6z", "σh(xy)"]),
    ("D2", ["C2z", "C2x"]), ("D3", ["C3z", "C2x"]),
    ("D4", ["C4z", "C2x"]), ("D6", ["C6z", "C2x"]),
    ("D2d", ["S4z", "C2x"]),
    ("D3h", ["C3z", "C2x", "σh(xy)"]),
    ("D3d", ["C3z", "C2x", "i"]),
    ("D2h", ["C2z", "C2x", "i"]),
    ("D4h", ["C4z", "C2x", "i"]),
    ("D6h", ["C6z", "C2x", "i"]),
    ("T", ["C2z", "C3[1,1,1]"]),
    ("Td", ["S4z", "C3[1,1,1]"]),
    ("Th", ["C2z", "C3[1,1,1]", "i"]),
    ("O", ["C4z", "C3[1,1,1]"]),
    ("Oh", ["C4z", "C3[1,1,1]", "i"]),
    # For third-rank tensors, C12 emulates the C∞ invariant subspace.
    ("Cinf", ["C12z"]), ("Cinfv", ["C12z", "σv(xz)"]),
])


def addOp(name: str, R: Any, *, replace: bool = False) -> bool:
    return opLibrary.addOp(name, R, replace=replace)


def opName(R: Any) -> str:
    return opLibrary.opName(R)


def libIndex(R: Any) -> int:
    return opLibrary.libIndex(R)


def toMatrix(op: Any) -> sp.Matrix:
    return opLibrary.toMatrix(op)


def _normalize_direction(u: sp.MatrixBase) -> tuple[sp.Matrix, bool]:
    """Use exact algebraic scale and make the first nonzero component positive."""
    v = _canonical(sp.Matrix(u))
    if sameQ(v, sp.zeros(3, 1)):
        raise ValueError("Expected nonzero direction")
    j = max(range(3), key=lambda i: abs(float(sp.N(v[i]))))
    normalized = sp.Matrix(v / sp.Abs(v[j])).applyfunc(sp.simplify)
    first = next(i for i, x in enumerate(normalized) if not sameQ([x], [0]))
    flipped = float(sp.N(normalized[first])) < 0
    return (-normalized if flipped else normalized), flipped


def rotInfo(P: Any) -> tuple[sp.Matrix, int]:
    """Axis and angle of a proper rotation, following Mathematica rotInfo."""
    R = _as_matrix(P)
    theta = float(math.acos(max(-1.0, min(1.0, (float(sp.N(sp.trace(R))) - 1) / 2))))
    w = sp.Matrix([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if sameQ(w, sp.zeros(3, 1)):
        basis = (R - I3).nullspace()
        w = basis[0] if basis else sp.Matrix([0, 0, 1])
    axis, flipped = _normalize_direction(w)
    if flipped:
        theta = 2 * math.pi - theta
    return axis, round(theta * 180 / math.pi)


def axisRow(u: Sequence[Any]) -> str:
    v = sp.Matrix(u)
    out = str(tuple(v))
    if abs(float(sp.N(v[2]))) < 1e-10:
        angle = round(math.degrees(math.atan2(float(sp.N(v[1])), float(sp.N(v[0])))))
        return f"{out} (in xy plane, {angle}° from x)"
    return out


def planeName(normal: Sequence[Any]) -> str:
    v = sp.Matrix(normal)
    for test, desc in (((1, 0, 0), "the yz plane"),
                       ((0, 1, 0), "the xz plane"),
                       ((0, 0, 1), "the xy plane")):
        if sameQ(v, sp.Matrix(test)):
            return f" ({desc})"
    return ""


def describeOp(R: Any) -> str:
    r = _as_matrix(R)
    if sameQ(r, I3):
        return "Identity: every point stays in place"
    if sameQ(r, -I3):
        return "Inversion through origin: (x,y,z) -> (-x,-y,-z)"
    if float(sp.N(r.det())) > 0:
        axis, deg = rotInfo(r)
        return f"Proper rotation by {deg}° (right-hand rule) about {axisRow(axis)}"
    axis, deg = rotInfo(-r)
    if deg == 180:
        return f"Mirror reflection through plane perpendicular to {tuple(axis)}{planeName(axis)}"
    return (f"Improper rotation: rotate {(deg + 180) % 360}° about "
            f"{axisRow(axis)}, then reflect through perpendicular plane")


# ------------------------- Section 2-3: user input --------------------------

def closeGroup(gens: Sequence[Any], *, max_order: int = MAX_GROUP_ORDER,
               library: SymmetryLibrary | None = None) -> list[sp.Matrix]:
    """Generate closure by right-multiplying generators (Mathematica logic)."""
    lib = library if library is not None else opLibrary
    G: list[sp.Matrix] = []
    seen: set[tuple[int, ...]] = set()
    gm = [lib.canonical(lib.toMatrix(x)) for x in gens]
    for g in gm:
        if _key(g) not in seen:
            G.append(g)
            seen.add(_key(g))
    cursor = 0
    while cursor < len(G):
        g = G[cursor]
        cursor += 1
        for h in gm:
            product = g * h
            key = _key(product)
            if key not in seen:
                G.append(lib.canonical(product))
                seen.add(key)
                if len(G) > max_order:
                    raise ValueError("Generated group exceeds the 512-operation limit; "
                                     "check whether your generators form a finite point group")
    return G


def Mprime(R: Any, Mvec: Sequence[Any]) -> sp.Matrix:
    """Axial magnetization transformation: M' = det(R) R M."""
    r = _as_matrix(R)
    return _canonical(r.det() * r * sp.Matrix(Mvec))


def classOf(R: Any, Mvec: Sequence[Any]) -> str:
    mp = Mprime(R, Mvec)
    v = sp.Matrix(Mvec)
    if sameQ(mp, v):
        return "H"
    if sameQ(mp, -v):
        return "K"
    return "-"


@dataclass
class GroupClassification:
    label: str
    G0: list[sp.Matrix]
    names: list[str]
    classes: list[str]
    HM: list[sp.Matrix]
    KM: list[sp.Matrix]
    neither: list[sp.Matrix]
    Mvec: sp.Matrix
    closure_added: list[str] = field(default_factory=list)
    coset_passed: bool | None = None

    def names_of(self, category: str) -> list[str]:
        return [name for name, cls in zip(self.names, self.classes) if cls == category]


def classify_group(*, inputMode: str = "Group", groupName: str = "C4v",
                   operationList: Sequence[Any] | None = None,
                   customOps: Mapping[str, Any] | None = None,
                   Mdirection: Sequence[Any] = (1, 0, 0),
                   library: SymmetryLibrary | None = None) -> GroupClassification:
    lib = library if library is not None else opLibrary
    for name, R in (customOps or {}).items():
        m = _as_matrix(R)
        if not sameQ(m * m.T, I3):
            raise ValueError(f"customOps[{name!r}] is not a 3×3 orthogonal matrix")
        lib.register_custom(name, m)
    if inputMode == "Group":
        if groupName not in presetGroups:
            raise ValueError(f"Unknown group {groupName!r}. Available: {', '.join(presetGroups)}")
        raw = presetGroups[groupName]
        groupLabel = groupName
    elif inputMode == "Operations":
        raw = list(operationList) if operationList is not None else ["E", "C2z", "σv(xz)", "σv(yz)"]
        groupLabel = "user-defined group"
    else:
        raise ValueError('inputMode must be "Group" or "Operations"')
    generators = [lib.toMatrix(g) for g in raw]
    if not all(sameQ(g * g.T, I3) for g in generators):
        raise ValueError("At least one operation is not an orthogonal matrix")
    given = [I3, *generators]
    distinct_given = {_key(x) for x in given}
    G0 = sorted(closeGroup(given, library=lib), key=lib.libIndex)
    closure_added = ([lib.opName(x) for x in G0 if _key(x) not in distinct_given]
                     if inputMode == "Operations" else [])
    m = sp.Matrix([_exact_number(x) for x in Mdirection])
    if m.shape != (3, 1) or sameQ(m, sp.zeros(3, 1)):
        raise ValueError("Mdirection must be a nonzero three-component vector")
    classes = [classOf(g, m) for g in G0]
    names = [lib.opName(g) for g in G0]
    HM = [g for g, c in zip(G0, classes) if c == "H"]
    KM = [g for g, c in zip(G0, classes) if c == "K"]
    neither = [g for g, c in zip(G0, classes) if c == "-"]
    coset_passed = None
    if KM:
        coset = [KM[0] * h for h in HM]
        coset_passed = (len(coset) == len(KM) and
                        all(any(sameQ(c, k) for k in KM) for c in coset))
    return GroupClassification(groupLabel, G0, names, classes, HM, KM, neither,
                               m, closure_added, coset_passed)


# ------------------------- Sections 4-5: NPEV -----------------------------

def chi_labels(coordinates: Sequence[str] = XYZ) -> list[str]:
    if len(coordinates) != 3:
        raise ValueError("coordinates must contain exactly three axis labels")
    return [f"χ_{i}{j}{k}" for i in coordinates for j in coordinates for k in coordinates]


def shg_constraints() -> sp.Matrix:
    """P_(jk) - I, enforcing chi_ijk = chi_ikj as in source notebook."""
    p = sp.zeros(27)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                p[9 * i + 3 * j + k, 9 * i + 3 * k + j] = 1
    return p - I27


def compositeMatrix(ops: Sequence[Any]) -> sp.Matrix:
    """Average A(3) = (1/|ops|) Σ_(g∈ops) R_g⊗R_g⊗R_g."""
    if not ops:
        raise ValueError("compositeMatrix requires at least one operation")
    matrix = sp.zeros(27)
    for op in ops:
        matrix += A3(op)
    return _canonical(matrix / len(ops))


def eigenSpace(A: sp.MatrixBase, lamb: int,
               shgDegenerate: bool = False) -> list[sp.Matrix]:
    """Exact common lambda eigenspace (plus optional SHG constraint).

    For averages of orthogonal actions and |lambda|=1, the eigenspace of the
    average is exactly the common eigenspace of the individual actions.
    """
    m = sp.Matrix(A) - lamb * I27
    if shgDegenerate:
        m = m.col_join(shg_constraints())
    return m.nullspace(simplify=False)


def _matrix_rank_of_vectors(vectors: Sequence[sp.Matrix]) -> int:
    return sp.Matrix.hstack(*vectors).rank() if vectors else 0


@dataclass
class TensorSpace:
    title: str
    basis: list[sp.Matrix]
    coordinates: tuple[str, ...]
    expressions: list[sp.Expr] = field(init=False)
    labels: list[str] = field(init=False)
    parameters: list[sp.Symbol] = field(init=False)
    nonzero: list[int] = field(init=False)
    representatives: dict[str, list[str]] = field(init=False)
    relations: list[dict[str, Any]] = field(init=False)

    def __post_init__(self) -> None:
        self.labels = chi_labels(self.coordinates)
        self.parameters = [sp.Symbol(f"a_{k + 1}") for k in range(len(self.basis))]
        self.expressions = [sp.expand(sum((self.basis[k][pos] * self.parameters[k]
                                          for k in range(len(self.basis))), sp.S.Zero))
                            for pos in range(27)]
        self.nonzero = [p for p, e in enumerate(self.expressions) if e != 0]
        self.representatives = {}
        for ak in self.parameters:
            names = [self.labels[p] for p, e in enumerate(self.expressions) if e == ak]
            names += ["-" + self.labels[p] for p, e in enumerate(self.expressions) if e == -ak]
            self.representatives[str(ak)] = names
        # The notebook prints expressions not equal to +/- a_k separately,
        # grouping lines which differ only by an overall minus sign.
        grouped: list[dict[str, Any]] = []
        visited: set[int] = set()
        for p in self.nonzero:
            expr = self.expressions[p]
            if expr in [*self.parameters, *[-x for x in self.parameters]] or p in visited:
                continue
            pos = [q for q in self.nonzero if self.expressions[q] == expr]
            neg = [q for q in self.nonzero if self.expressions[q] == -expr]
            visited.update(pos + neg)
            grouped.append({"components": [self.labels[q] for q in pos] +
                                           ["-" + self.labels[q] for q in neg],
                            "expression": expr})
        self.relations = grouped

    @property
    def independent_count(self) -> int:
        return len(self.basis)

    @property
    def nonvanishing_count(self) -> int:
        return len(self.nonzero)

    @property
    def nonvanishing_labels(self) -> list[str]:
        return [self.labels[p] for p in self.nonzero]

    def eigenvector_table(self, full: bool = True) -> list[dict[str, Any]]:
        positions = range(27) if full else self.nonzero
        return [{"position": p, "component": self.labels[p],
                 "expression": str(self.expressions[p]),
                 "V": [str(v[p]) for v in self.basis]} for p in positions]


def showSpace(ns: list[sp.Matrix], title: str,
              coordinates: Sequence[str] = XYZ) -> TensorSpace:
    """Generate the notebook's nonvanishing/independent/relationship tables."""
    return TensorSpace(title, ns, tuple(coordinates))


@dataclass
class AnalysisResult:
    classification: GroupClassification
    shgDegenerate: bool
    coordinates: tuple[str, ...]
    A0: sp.Matrix
    without_M: TensorSpace
    AH: sp.Matrix
    allowed_M: TensorSpace
    AK: sp.Matrix | None
    even: TensorSpace | None
    odd: TensorSpace | None
    check_route1: bool | None
    check_zero_even: bool | None

    def numerical_eigensystem(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return eigenvalues and eigenvectors (COLUMNS), as in NumPy."""
        if self.AK is None:
            return None
        vals, vectors = np.linalg.eig(_array(self.AK))
        inds = np.argsort(-np.real(vals))
        return np.real_if_close(vals[inds]), np.real_if_close(vectors[:, inds])


def analyze(*, inputMode: str = "Group", groupName: str = "C4v",
            operationList: Sequence[Any] | None = None,
            customOps: Mapping[str, Any] | None = None,
            Mdirection: Sequence[Any] = (1, 0, 0), shgDegenerate: bool = False,
            coordinates: Sequence[str] = XYZ) -> AnalysisResult:
    """Run all original notebook sections and consistency checks."""
    group = classify_group(inputMode=inputMode, groupName=groupName,
                           operationList=operationList, customOps=customOps,
                           Mdirection=Mdirection)
    A0 = compositeMatrix(group.G0)
    V0 = eigenSpace(A0, 1, shgDegenerate)
    without_M = showSpace(V0, f"χ(2) WITHOUT magnetization (point group {group.label})", coordinates)
    AH = compositeMatrix(group.HM)
    VH = eigenSpace(AH, 1, shgDegenerate)
    allowed_M = showSpace(VH, "χ(2) allowed with M (H_M constraints only)", coordinates)
    if not group.KM:
        return AnalysisResult(group, shgDegenerate, tuple(coordinates), A0, without_M,
                              AH, allowed_M, None, None, None, None, None)
    AK = compositeMatrix(group.KM)
    Veven = eigenSpace(AK, 1, shgDegenerate)
    Vodd = eigenSpace(AK, -1, shgDegenerate)
    even = showSpace(Veven, "Magnetization-EVEN χ(2) (λ=+1)", coordinates)
    odd = showSpace(Vodd, "Magnetization-ODD χ(2) (λ=-1)", coordinates)
    # Exact version of the two checks at the end of the notebook.
    check_route1 = (len(VH) == len(Veven) + len(Vodd) and
                    _matrix_rank_of_vectors([*VH, *Veven, *Vodd]) == len(VH))
    check_zero_even = (_matrix_rank_of_vectors([*Veven, *V0]) == len(Veven))
    return AnalysisResult(group, shgDegenerate, tuple(coordinates), A0, without_M,
                          AH, allowed_M, AK, even, odd, check_route1, check_zero_even)


# ------------------------------ Display/export ----------------------------

def _fmt_matrix(matrix: sp.MatrixBase) -> str:
    return sp.pretty(matrix, use_unicode=True)


def _space_lines(space: TensorSpace, *, full: bool = False) -> list[str]:
    lines = [f"\n== {space.title} ==",
             f"Non-vanishing tensor elements: {space.nonvanishing_count}",
             f"Independent tensor elements: {space.independent_count}"]
    if not space.basis:
        return lines + ["No non-vanishing elements."]
    lines.append("Independent parameters / representatives:")
    for param, components in space.representatives.items():
        lines.append(f"  {param}: {', '.join(components) or '(linear combination; see table)'}")
    if space.relations:
        lines.append("Linear relationships (a leading minus denotes the opposite sign):")
        for rel in space.relations:
            lines.append(f"  {', '.join(rel['components'])} = {rel['expression']}")
    lines.append("Eigenvector table (nonzero entries):")
    for row in space.eigenvector_table(full=False):
        lines.append(f"  {row['position']:2d}  {row['component']:<8} = "
                     f"{row['expression']:<25}  V={row['V']}")
    if full:
        lines.append("Full eigenvector table (27 positions):")
        for row in space.eigenvector_table(full=True):
            lines.append(f"  {row['position']:2d}  {row['component']:<8} = "
                         f"{row['expression']:<25}  V={row['V']}")
    return lines


def report_lines(result: AnalysisResult, *, full: bool = False) -> list[str]:
    c = result.classification
    lines = ["NPEV χ(2) with magnetization — Route 2",
             f"Group: {c.label}, order {len(c.G0)}, M ∥ {list(c.Mvec)}",
             f"Mode: {'SHG (j↔k)' if result.shgDegenerate else 'SFG (no intrinsic permutation)'}",
             f"H_M ({len(c.HM)}): {', '.join(c.names_of('H'))}",
             f"K_M ({len(c.KM)}): {', '.join(c.names_of('K'))}",
             f"Neither ({len(c.neither)}): {', '.join(c.names_of('-'))}"]
    if c.closure_added:
        lines.append(f"WARNING: provided operations were not closed. Added: {', '.join(c.closure_added)}")
    if c.coset_passed is not None:
        lines.append(f"Coset K_M = g0 H_M: {'PASSED' if c.coset_passed else 'FAILED'}")
    if full:
        lines.append("\nOperation classification table (R, det(R), M'=det(R)R.M):")
        for r, name, cat in zip(c.G0, c.names, c.classes):
            lines.append(f"  {name} | det={r.det()} | class={cat} | M'={list(Mprime(r, c.Mvec))}")
            lines.append(_fmt_matrix(r))
    lines.extend(_space_lines(result.without_M, full=full))
    if result.AK is None:
        lines.extend(["\nK_M is empty: no operation reverses M along this direction.",
                      "Route 2 cannot assign magnetization parity from symmetry alone."])
        lines.extend(_space_lines(result.allowed_M, full=full))
    else:
        lines.append(f"\nRoute 2 average A(3) over {len(c.KM)} K_M operations")
        if full:
            lines.append("27×27 composite A(3) matrix:")
            lines.append(_fmt_matrix(result.AK))
            vals, vecs = result.numerical_eigensystem()  # type: ignore[misc]
            lines.append("All 27 eigenvalues and numerical eigenvectors (rows):")
            for j in range(27):
                lines.append(f"  #{j+1:2} λ={vals[j]:.6g}  "
                             + np.array2string(vecs[:, j], precision=5, suppress_small=True))
        lines.extend(_space_lines(result.even, full=full))   # type: ignore[arg-type]
        lines.extend(_space_lines(result.odd, full=full))    # type: ignore[arg-type]
        lines.append(f"\nSUMMARY for {c.label}, M ∥ {list(c.Mvec)}:")
        lines.append(f"  Without M: {result.without_M.nonvanishing_count} nonzero "
                     f"({result.without_M.independent_count} independent)")
        lines.append(f"  Even: {result.even.nonvanishing_count} nonzero "  # type: ignore[union-attr]
                     f"({result.even.independent_count} independent)")  # type: ignore[union-attr]
        lines.append(f"  Odd: {result.odd.nonvanishing_count} nonzero "    # type: ignore[union-attr]
                     f"({result.odd.independent_count} independent)")  # type: ignore[union-attr]
        lines.append("  Odd components: " + ", ".join(result.odd.nonvanishing_labels))  # type: ignore[union-attr]
        lines.append("Route 1 check (H_M = EVEN ⊕ ODD): " +
                     ("PASSED" if result.check_route1 else "FAILED"))
        lines.append("Zero-M-allowed components lie in EVEN space: " +
                     ("PASSED" if result.check_zero_even else "FAILED"))
    return lines


def _sympy_json(x: Any) -> Any:
    if isinstance(x, sp.MatrixBase):
        return [[str(v) for v in row] for row in x.tolist()]
    if isinstance(x, sp.Basic):
        return str(x)
    if isinstance(x, np.ndarray):
        return [_sympy_json(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        return _sympy_json(x.item())
    if isinstance(x, complex):
        return {"real": x.real, "imag": x.imag}
    if isinstance(x, (list, tuple)):
        return [_sympy_json(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _sympy_json(v) for k, v in x.items()}
    return x


def _space_json(space: TensorSpace | None) -> Any:
    if space is None:
        return None
    return {"title": space.title,
            "nonvanishing_count": space.nonvanishing_count,
            "independent_count": space.independent_count,
            "nonvanishing_components": space.nonvanishing_labels,
            "basis_rows": [_sympy_json(v.T)[0] for v in space.basis],
            "representatives": space.representatives,
            "relationships": [{"components": r["components"], "expression": str(r["expression"])}
                              for r in space.relations],
            "tensor_table_all_27": space.eigenvector_table(full=True)}


def export_json(result: AnalysisResult, path: str | Path) -> None:
    c = result.classification
    out = {"source": "NPEV_chi2_Magnetization_Route2_updated(2).nb",
           "group": c.label, "Mdirection": _sympy_json(c.Mvec.T)[0],
           "shgDegenerate": result.shgDegenerate, "coordinates": list(result.coordinates),
           "group_order": len(c.G0), "operations": [
               {"name": name, "R": _sympy_json(R), "detR": str(R.det()),
                "Mprime": _sympy_json(Mprime(R, c.Mvec).T)[0], "set": cls}
               for name, R, cls in zip(c.names, c.G0, c.classes)],
           "H_M": c.names_of("H"), "K_M": c.names_of("K"),
           "neither": c.names_of("-"), "closure_added": c.closure_added,
           "coset_passed": c.coset_passed,
           "A0": _sympy_json(result.A0),
           "AH": _sympy_json(result.AH),
           "AK": _sympy_json(result.AK) if result.AK is not None else None,
           "without_M": _space_json(result.without_M),
           "allowed_M": _space_json(result.allowed_M),
           "magnetization_even": _space_json(result.even),
           "magnetization_odd": _space_json(result.odd),
           "check_route1": result.check_route1,
           "check_zero_even": result.check_zero_even}
    eig = result.numerical_eigensystem()
    if eig is not None:
        out["numerical_eigenvalues_AK"] = _sympy_json(eig[0])
        out["numerical_eigenvectors_AK_columns"] = _sympy_json(eig[1])
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_md(result: AnalysisResult, path: str | Path, *, full: bool = True) -> None:
    """Save a readable report, including the notebook's full tables if full."""
    lines = report_lines(result, full=full)
    txt = "# NPEV χ(2) with magnetization — Route 2\n\n```text\n" + "\n".join(lines[1:]) + "\n```\n"
    Path(path).write_text(txt, encoding="utf-8")


def library_lines(*, show_matrices: bool = True) -> list[str]:
    lines = [f"Symmetry operation library: {len(opLibrary.operations)} unique operations"]
    for j, (name, R) in enumerate(opLibrary.operations.items(), 1):
        lines.append(f"{j:2d}. {name}: {describeOp(R)}")
        if show_matrices:
            lines.append(_fmt_matrix(R))
    return lines


def group_lines() -> list[str]:
    return [f"Preset point groups: {len(presetGroups)}"] + [
        f"{name:7} generators: {', '.join(gens)}" for name, gens in presetGroups.items()]


def _load_custom_ops(path: str) -> Mapping[str, Any]:
    ops = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(ops, dict):
        raise ValueError("Custom operations JSON must be an object: name -> 3×3 matrix")
    return ops


def cli(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="C4v", help="Preset point group (default: C4v)")
    p.add_argument("--mode", choices=("group", "operations"), default="group")
    p.add_argument("--operations", nargs="+", metavar="NAME", help="Operation names for --mode operations")
    p.add_argument("--M", nargs=3, metavar=("MX", "MY", "MZ"), default=["1", "0", "0"],
                   help="Magnetization direction (default: 1 0 0); accepts sqrt(2), fractions, etc.")
    p.add_argument("--shg", action="store_true", help="Impose χ_ijk = χ_ikj; default SFG")
    p.add_argument("--coords", nargs=3, default=list(XYZ), metavar=("X", "Y", "Z"))
    p.add_argument("--custom-ops", metavar="JSON", help="JSON object of additional named 3×3 matrices")
    p.add_argument("--list-ops", action="store_true", help="List all operations, descriptions and matrices")
    p.add_argument("--list-groups", action="store_true", help="List preset groups and generators")
    p.add_argument("--full", action="store_true", help="Show 27×27 AK, 27 eigenpairs and full 27-row tensor tables")
    p.add_argument("--export-json", metavar="PATH", help="Export all matrices, basis vectors, eigensystem, tables")
    p.add_argument("--export-md", metavar="PATH", help="Export a readable Markdown report (full tables)")
    args = p.parse_args(argv)
    try:
        if args.list_ops:
            print("\n".join(library_lines()))
            return 0
        if args.list_groups:
            print("\n".join(group_lines()))
            return 0
        custom = _load_custom_ops(args.custom_ops) if args.custom_ops else None
        result = analyze(inputMode="Operations" if args.mode == "operations" else "Group",
                         groupName=args.group, operationList=args.operations,
                         customOps=custom, Mdirection=[_exact_number(x) for x in args.M],
                         shgDegenerate=args.shg, coordinates=args.coords)
        print("\n".join(report_lines(result, full=args.full)))
        if args.export_json:
            export_json(result, args.export_json)
            print(f"Saved full JSON to {args.export_json}")
        if args.export_md:
            export_md(result, args.export_md, full=True)
            print(f"Saved Markdown report to {args.export_md}")
        return 0 if (result.check_route1 is not False and result.check_zero_even is not False) else 2
    except (ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
