#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Desktop GUI for NPEV chi(2) with magnetization, Route 2.

Place beside NPEV_chi2_Magnetization_Route2.py and run:
    python NPEV_Route2_GUI.py

Dependencies: NumPy, SymPy, and Tkinter (usually bundled with Python).

The underlying Mathematica implementation works on *point-group* matrices. For
convenience the GUI accepts International space-group numbers (1--230) and maps
them to their crystallographic point group. It deliberately DOES NOT simulate
translation, screw/glide, site, finite-wave-vector, or space-group setting
information. The tensor components use the backend's fixed Cartesian setting;
not every crystallographic setting shares that orientation.

Results and calculations are delegated to NPEV_chi2_Magnetization_Route2.py,
not reimplemented here. Selecting a space group with the -3 (C3i) point group
uses C3z and inversion as generators because the original preset lacks C3i.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import queue
import re
import sys
import threading
import traceback
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import sympy as sp

from NPEV_chi2_Magnetization_Route2 import (
    analyze,
    describeOp,
    export_json,
    export_md,
    Mprime,
    opLibrary,
    presetGroups,
    report_lines,
)

# Ranges are International Tables space-group numbers grouped by point group.
# 147--148 (-3 / C3i) are not named in the original 34-group library; they are
# constructed from {C3z, inversion} using its existing operations.
SPACE_GROUP_RANGES: tuple[tuple[int, int, str], ...] = (
    (1, 1, "C1"), (2, 2, "Ci"), (3, 5, "C2"), (6, 9, "Cs"),
    (10, 15, "C2h"), (16, 24, "D2"), (25, 46, "C2v"),
    (47, 74, "D2h"), (75, 80, "C4"), (81, 82, "S4"),
    (83, 88, "C4h"), (89, 98, "D4"), (99, 110, "C4v"),
    (111, 122, "D2d"), (123, 142, "D4h"),
    (143, 146, "C3"), (147, 148, "C3i"), (149, 155, "D3"),
    (156, 161, "C3v"), (162, 167, "D3d"),
    (168, 173, "C6"), (174, 174, "C3h"), (175, 176, "C6h"),
    (177, 182, "D6"), (183, 186, "C6v"), (187, 190, "D3h"),
    (191, 194, "D6h"), (195, 199, "T"), (200, 206, "Th"),
    (207, 214, "O"), (215, 220, "Td"), (221, 230, "Oh"),
)

# A few identifying examples. The number remains authoritative; these examples
# are not needed for computation and aren't presented as a complete symbol list.
FAMILIAR_SPACE_GROUPS = {
    1: "P1", 2: "P-1", 4: "P21", 15: "C2/c", 62: "Pnma",
    99: "P4mm", 123: "P4/mmm", 147: "P-3", 148: "R-3",
    156: "P3m1", 174: "P-6", 187: "P-6m2", 194: "P63/mmc",
    216: "F-43m", 221: "Pm-3m", 225: "Fm-3m", 227: "Fd-3m",
    230: "Ia-3d",
}


def space_group_point_group(number: int) -> str:
    """Convert International space-group number (1--230) to Schoenflies label."""
    if not 1 <= number <= 230:
        raise ValueError("Space-group number must be between 1 and 230")
    for first, last, point_group in SPACE_GROUP_RANGES:
        if first <= number <= last:
            return point_group
    raise AssertionError("Space-group mapping is incomplete")


def space_group_choices() -> list[str]:
    options = []
    for n in range(1, 231):
        symbol = FAMILIAR_SPACE_GROUPS.get(n)
        suffix = f"  {symbol}" if symbol else ""
        options.append(f"No. {n:03d}{suffix}  →  {space_group_point_group(n)}")
    return options


def split_operation_names(raw: str) -> tuple[str, ...]:
    """Split a custom group list without breaking names such as C3[1,1,1]."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch in ",;\n" and depth == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf.clear()
        else:
            buf.append(ch)
    part = "".join(buf).strip()
    if part:
        parts.append(part)
    return tuple(parts)


def parse_space_group(value: str) -> int:
    match = re.search(r"\b(?:No\.\s*)?(\d{1,3})\b", value.strip())
    if match is None:
        raise ValueError("Select a space-group number between 1 and 230")
    number = int(match.group(1))
    space_group_point_group(number)
    return number


@dataclass(frozen=True)
class GUISettings:
    selection_mode: str
    point_group: str
    space_group: int | None
    operations: tuple[str, ...]
    custom_ops_json: str | None
    magnetization: tuple[str, str, str]
    shg: bool
    coordinates: tuple[str, str, str]


def compute(settings: GUISettings):
    """Pure adapter from GUI settings to the unchanged original Python backend."""
    kwargs: dict[str, Any] = dict(
        Mdirection=[sp.sympify(x, locals={"sqrt": sp.sqrt}) for x in settings.magnetization],
        shgDegenerate=settings.shg,
        coordinates=settings.coordinates,
    )
    if settings.selection_mode == "Point group":
        kwargs.update(inputMode="Group", groupName=settings.point_group)
    elif settings.selection_mode == "Space group #":
        if settings.space_group is None:
            raise ValueError("Choose a space-group number")
        group = space_group_point_group(settings.space_group)
        if group == "C3i":
            kwargs.update(inputMode="Operations", operationList=["C3z", "i"])
        else:
            kwargs.update(inputMode="Group", groupName=group)
    elif settings.selection_mode == "Custom operations":
        if not settings.operations:
            raise ValueError("Enter one or more symmetry operations")
        kwargs.update(inputMode="Operations", operationList=list(settings.operations))
    else:
        raise ValueError("Invalid symmetry selection mode")

    if settings.custom_ops_json:
        path = Path(settings.custom_ops_json)
        custom_ops = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(custom_ops, dict):
            raise ValueError("Custom operation JSON must be a dictionary of name → 3×3 matrix")
        kwargs["customOps"] = custom_ops
    result = analyze(**kwargs)
    if settings.selection_mode == "Space group #":
        num = settings.space_group
        point_group = space_group_point_group(num)
        result.classification.label = f"SG No. {num} → {point_group}"
        # C3i is intentionally generated from two operations, not an incomplete
        # user-supplied list of all the symmetry elements.
        if point_group == "C3i":
            result.classification.closure_added.clear()
    return result


COLORS = {
    "navy": "#142a43", "blue": "#2563a8", "blue_dark": "#184b80",
    "blue_tint": "#edf4fc", "muted": "#58677a", "border": "#dce4ee",
    "bg": "#f5f7fb", "white": "#ffffff", "green": "#147d63",
    "red": "#b54343", "text": "#192c42",
}


class ScrollFrame(ttk.Frame):
    """A small scrollable sidebar for narrow screens."""
    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, background=COLORS["bg"], highlightthickness=0, width=310)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bar.pack(side="right", fill="y")
        self.content = ttk.Frame(self.canvas, style="Sidebar.TFrame")
        self.window_id = self.canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.content.bind("<Configure>", self._refresh)
        self.canvas.bind("<Configure>", self._resize)

    def _refresh(self, _):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _resize(self, event):
        self.canvas.itemconfigure(self.window_id, width=event.width)


class Route2App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Magnetization-Dependent χ(2) · Route 2")
        self.geometry("1240x840")
        self.minsize(1020, 650)
        self.configure(background=COLORS["bg"])
        self._configure_styles()
        self._result = None
        self._jobs: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._running = False
        self._space_choices = space_group_choices()
        self._build_ui()
        self._mode_changed()
        self._group_changed()

    def _configure_styles(self):
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("Sidebar.TFrame", background=COLORS["bg"])
        style.configure("TLabel", background=COLORS["bg"], foreground=COLORS["text"], font=("Segoe UI", 10))
        style.configure("Muted.TLabel", foreground=COLORS["muted"], font=("Segoe UI", 9))
        style.configure("Header.TLabel", foreground=COLORS["navy"], font=("Segoe UI", 11, "bold"))
        style.configure("Note.TLabel", foreground=COLORS["muted"], wraplength=305, font=("Segoe UI", 9))
        style.configure("TLabelframe", background=COLORS["bg"], bordercolor=COLORS["border"])
        style.configure("TLabelframe.Label", background=COLORS["bg"], foreground=COLORS["navy"],
                        font=("Segoe UI", 10, "bold"))
        style.configure("TCombobox", font=("Segoe UI", 10), padding=5)
        style.configure("TEntry", padding=5)
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 7))
        style.configure("Accent.TButton", background=COLORS["blue"], foreground="white",
                        font=("Segoe UI", 10, "bold"), padding=(13, 10), borderwidth=0)
        style.map("Accent.TButton", background=[("pressed", COLORS["blue_dark"]),
                                                   ("active", COLORS["blue_dark"]),
                                                   ("disabled", "#b9c6d6")],
                  foreground=[("disabled", COLORS["white"])])
        style.configure("TNotebook", background=COLORS["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", background="#e7edf4", padding=(13, 10),
                        font=("Segoe UI", 10))
        style.map("TNotebook.Tab", background=[("selected", COLORS["white"])],
                  foreground=[("selected", COLORS["blue_dark"])])
        style.configure("Treeview", font=("Consolas", 10), rowheight=27,
                        background=COLORS["white"], fieldbackground=COLORS["white"],
                        foreground=COLORS["text"], bordercolor=COLORS["border"])
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), padding=7,
                        background="#eaf0f7", foreground=COLORS["navy"])
        style.map("Treeview", background=[("selected", "#d5e8fa")],
                  foreground=[("selected", COLORS["navy"])])

    def _build_ui(self):
        header = tk.Frame(self, bg=COLORS["navy"], height=82)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="NPEV  /  χ⁽²⁾ symmetry analyzer", bg=COLORS["navy"], fg="white",
                 font=("Segoe UI", 19, "bold")).pack(anchor="w", padx=24, pady=(13, 0))
        tk.Label(header, text="Route 2 · magnetization-even and magnetization-odd tensor analysis",
                 bg=COLORS["navy"], fg="#c0d2e7", font=("Segoe UI", 10)).pack(
                     anchor="w", padx=26, pady=(0, 8))

        main = ttk.Panedwindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=12, pady=12)
        left = ttk.Frame(main)
        main.add(left, weight=0)
        self.sidebar = ScrollFrame(left)
        self.sidebar.pack(fill="both", expand=True)
        self._build_sidebar(self.sidebar.content)
        sticky_actions = ttk.Frame(left, padding=(12, 6, 12, 8))
        sticky_actions.pack(fill="x", side="bottom")
        self.run_button = ttk.Button(sticky_actions, text="▶  Run analysis", style="Accent.TButton",
                                     command=self._run)
        self.run_button.pack(fill="x")

        right = ttk.Frame(main)
        main.add(right, weight=1)
        actionbar = ttk.Frame(right)
        actionbar.pack(fill="x", padx=(8, 0), pady=(0, 10))
        self.export_md_button = ttk.Button(actionbar, text="Export report .md", command=self._save_md,
                                           state="disabled")
        self.export_md_button.pack(side="right", padx=(8, 0))
        self.export_json_button = ttk.Button(actionbar, text="Export data .json", command=self._save_json,
                                             state="disabled")
        self.export_json_button.pack(side="right", padx=(8, 0))
        self.copy_button = ttk.Button(actionbar, text="Copy summary", command=self._copy_summary,
                                      state="disabled")
        self.copy_button.pack(side="right", padx=(8, 0))
        ttk.Label(actionbar, text="RESULTS", style="Header.TLabel").pack(side="left", padx=(10, 0))

        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill="both", expand=True, padx=(8, 0))
        self.pages: dict[str, ttk.Frame] = {}
        for name in ("Overview", "Operations", "Without M", "Allowed (Hₘ)", "Even", "Odd",
                     "Matrices", "Eigenpairs", "Text report"):
            page = ttk.Frame(self.notebook)
            self.pages[name] = page
            self.notebook.add(page, text=name)
        self._empty_page("Overview", "Choose a symmetry group and select Run analysis to begin.")

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=16, pady=(0, 11))
        self.status_var = tk.StringVar(value="Ready · point-group analysis uses the original Route 2 backend")
        ttk.Label(bottom, textvariable=self.status_var, style="Muted.TLabel").pack(side="left")
        self.progress = ttk.Progressbar(bottom, mode="indeterminate", length=165)
        self.progress.pack(side="right")

    def _build_sidebar(self, parent):
        outer = ttk.Frame(parent, padding=12)
        outer.pack(fill="both", expand=True)
        title = ttk.Label(outer, text="1  Symmetry selection", style="Header.TLabel")
        title.pack(anchor="w", pady=(4, 9))
        self.selection_mode = tk.StringVar(value="Point group")
        mode = ttk.Combobox(outer, textvariable=self.selection_mode, state="readonly",
                            values=("Point group", "Space group #", "Custom operations"))
        mode.pack(fill="x", pady=(0, 10))
        mode.bind("<<ComboboxSelected>>", lambda _: self._mode_changed())

        self.point_group_frame = ttk.Frame(outer)
        self.point_group_frame.pack(fill="x")
        ttk.Label(self.point_group_frame, text="Point group (Schoenflies)").pack(anchor="w")
        self.point_group_var = tk.StringVar(value="C4v")
        pg = ttk.Combobox(self.point_group_frame, textvariable=self.point_group_var,
                          values=list(presetGroups), state="readonly")
        pg.pack(fill="x", pady=(4, 7))
        pg.bind("<<ComboboxSelected>>", lambda _: self._group_changed())
        self.group_details = ttk.Label(self.point_group_frame, style="Note.TLabel")
        self.group_details.pack(fill="x", pady=(0, 6))

        self.space_group_frame = ttk.Frame(outer)
        ttk.Label(self.space_group_frame, text="International space-group number").pack(anchor="w")
        self.space_group_var = tk.StringVar(value=self._space_choices[98])  # No. 99 -> C4v
        sg_combo = ttk.Combobox(self.space_group_frame, textvariable=self.space_group_var,
                                values=self._space_choices, state="normal")
        sg_combo.pack(fill="x", pady=(4, 6))
        sg_combo.bind("<<ComboboxSelected>>", lambda _: self._group_changed())
        sg_combo.bind("<FocusOut>", lambda _: self._group_changed())
        self.space_details = ttk.Label(self.space_group_frame, style="Note.TLabel")
        self.space_details.pack(fill="x", pady=(0, 6))
        ttk.Label(self.space_group_frame, style="Note.TLabel",
                  text="Space group is reduced to its point group. Translational, screw/glide and setting-specific effects are not included.").pack(fill="x")

        self.custom_frame = ttk.Frame(outer)
        ttk.Label(self.custom_frame, text="Operation names (comma or newline separated)").pack(anchor="w")
        self.ops_edit = scrolledtext.ScrolledText(self.custom_frame, height=5, font=("Consolas", 10),
                                                 wrap="word", relief="solid", borderwidth=1)
        self.ops_edit.insert("1.0", "E, C2z, σv(xz), σv(yz)")
        self.ops_edit.pack(fill="x", pady=(5, 5))
        ttk.Button(self.custom_frame, text="Browse operation library…",
                   command=self._browse_operations).pack(fill="x", pady=(0, 6))
        ttk.Label(self.custom_frame, style="Note.TLabel",
                  text="The supplied operations are closed automatically into a finite group, as in the Python port.").pack(fill="x")

        self.symmetry_separator = ttk.Separator(outer)
        self.symmetry_separator.pack(fill="x", pady=15)
        ttk.Label(outer, text="2  Magnetization direction", style="Header.TLabel").pack(anchor="w", pady=(0, 8))
        ttk.Label(outer, text="M is an axial vector: M′ = det(R) R M", style="Muted.TLabel").pack(anchor="w")
        self.direction_preset = tk.StringVar(value="+x  (1, 0, 0)")
        directions = ("+x  (1, 0, 0)", "+y  (0, 1, 0)", "+z  (0, 0, 1)",
                      "[110]  (1, 1, 0)", "[111]  (1, 1, 1)", "Custom")
        d = ttk.Combobox(outer, values=directions, textvariable=self.direction_preset, state="readonly")
        d.pack(fill="x", pady=(6, 7))
        d.bind("<<ComboboxSelected>>", self._choose_direction)
        xyzframe = ttk.Frame(outer)
        xyzframe.pack(fill="x")
        self.m_vars = [tk.StringVar(value=x) for x in ("1", "0", "0")]
        for k, (axis, val) in enumerate(zip("xyz", self.m_vars)):
            cell = ttk.Frame(xyzframe)
            cell.grid(row=0, column=k, padx=(0 if k == 0 else 6, 0), sticky="ew")
            xyzframe.columnconfigure(k, weight=1)
            ttk.Label(cell, text=f"M{axis}", style="Muted.TLabel").pack(anchor="w")
            ent = ttk.Entry(cell, textvariable=val, justify="center", width=7)
            ent.pack(fill="x", pady=(3, 0))
            val.trace_add("write", self._manual_direction)

        ttk.Separator(outer).pack(fill="x", pady=15)
        ttk.Label(outer, text="3  Optical response", style="Header.TLabel").pack(anchor="w", pady=(0, 8))
        self.response = tk.StringVar(value="SFG")
        r1 = ttk.Radiobutton(outer, text="SFG · independent j and k", variable=self.response, value="SFG")
        r2 = ttk.Radiobutton(outer, text="SHG · impose χᵢⱼₖ = χᵢₖⱼ", variable=self.response, value="SHG")
        r1.pack(anchor="w", pady=2)
        r2.pack(anchor="w", pady=2)

        ttk.Separator(outer).pack(fill="x", pady=15)
        ttk.Label(outer, text="Advanced input", style="Header.TLabel").pack(anchor="w", pady=(0, 8))
        ttk.Label(outer, text="Coordinate labels", style="Muted.TLabel").pack(anchor="w")
        cframe = ttk.Frame(outer)
        cframe.pack(fill="x", pady=(4, 10))
        self.coord_vars = [tk.StringVar(value=x) for x in "xyz"]
        for k, coord in enumerate(self.coord_vars):
            cframe.columnconfigure(k, weight=1)
            ttk.Entry(cframe, textvariable=coord, justify="center", width=6).grid(
                row=0, column=k, padx=(0 if k == 0 else 5, 0), sticky="ew")
        ttk.Label(outer, text="Custom operation matrices (.json)", style="Muted.TLabel").pack(anchor="w")
        file_row = ttk.Frame(outer)
        file_row.pack(fill="x", pady=(4, 12))
        self.custom_json_var = tk.StringVar()
        ttk.Entry(file_row, textvariable=self.custom_json_var).pack(side="left", expand=True, fill="x")
        ttk.Button(file_row, text="…", width=3, command=self._select_json).pack(side="right", padx=(5, 0))

        ttk.Label(outer, text="Calculations run separately so the window stays responsive.",
                  style="Note.TLabel").pack(fill="x", pady=(4, 8))

    def _empty_page(self, name: str, text: str):
        tab = self.pages[name]
        for child in tab.winfo_children():
            child.destroy()
        ttk.Label(tab, text=text, style="Muted.TLabel").pack(anchor="center", padx=22, pady=45)

    def _mode_changed(self):
        for section in (self.point_group_frame, self.space_group_frame, self.custom_frame):
            section.pack_forget()
        mode = self.selection_mode.get()
        chosen = {"Point group": self.point_group_frame,
                  "Space group #": self.space_group_frame,
                  "Custom operations": self.custom_frame}[mode]
        chosen.pack(fill="x", before=self.symmetry_separator)
        self._group_changed()

    def _group_changed(self):
        if self.selection_mode.get() == "Point group":
            group = self.point_group_var.get()
            self.group_details.configure(text=f"Generators: {', '.join(presetGroups.get(group, []))}")
        else:
            try:
                number = parse_space_group(self.space_group_var.get())
                group = space_group_point_group(number)
                text = f"Equivalent point group: {group}"
                if group == "C3i":
                    text += "\nGenerated from C3z + inversion"
                else:
                    text += f"\nGenerators: {', '.join(presetGroups[group])}"
            except ValueError:
                text = "Enter a number from 1 to 230"
            self.space_details.configure(text=text)

    def _choose_direction(self, _=None):
        choice = self.direction_preset.get()
        mapping = {"+x": ("1", "0", "0"), "+y": ("0", "1", "0"),
                   "+z": ("0", "0", "1"), "[110]": ("1", "1", "0"),
                   "[111]": ("1", "1", "1")}
        for prefix, numbers in mapping.items():
            if choice.startswith(prefix):
                for v, num in zip(self.m_vars, numbers):
                    v.set(num)
                self.direction_preset.set(choice)
                return

    def _manual_direction(self, *_):
        self.direction_preset.set("Custom")

    def _select_json(self):
        path = filedialog.askopenfilename(parent=self, title="Select custom operation matrices",
                                          filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if path:
            self.custom_json_var.set(path)

    def _browse_operations(self):
        win = tk.Toplevel(self)
        win.title("Symmetry operation library")
        win.geometry("830x580")
        win.transient(self)
        top = ttk.Frame(win, padding=12)
        top.pack(fill="both", expand=True)
        ttk.Label(top, text=f"{len(opLibrary.operations)} library operations · double-click to add",
                  style="Header.TLabel").pack(anchor="w", pady=(0, 8))
        filter_var = tk.StringVar()
        ttk.Entry(top, textvariable=filter_var).pack(fill="x", pady=(0, 7))
        tree, _, _ = self._tree(top, ("Name", "Description"), widths=(155, 570))
        details = scrolledtext.ScrolledText(top, height=7, font=("Consolas", 10), wrap="none")
        details.pack(fill="x", pady=(10, 0))

        def populate(*_):
            for item in tree.get_children():
                tree.delete(item)
            term = filter_var.get().lower().strip()
            for name, matrix in opLibrary.operations.items():
                desc = describeOp(matrix)
                if term in name.lower() or term in desc.lower():
                    tree.insert("", "end", values=(name, desc))

        def select(_=None):
            selected = tree.selection()
            if not selected:
                return
            name = tree.item(selected[0], "values")[0]
            mat = opLibrary.operations[name]
            details.configure(state="normal")
            details.delete("1.0", "end")
            details.insert("1.0", f"{name}\n\n{sp.pretty(mat, use_unicode=True)}\n\n{describeOp(mat)}")
            details.configure(state="disabled")

        def add(_=None):
            selected = tree.selection()
            if selected:
                name = tree.item(selected[0], "values")[0]
                existing = self.ops_edit.get("1.0", "end").strip()
                sep = ", " if existing else ""
                self.ops_edit.insert("end", sep + name)
                self.selection_mode.set("Custom operations")
                self._mode_changed()

        filter_var.trace_add("write", populate)
        tree.bind("<<TreeviewSelect>>", select)
        tree.bind("<Double-1>", add)
        ttk.Button(top, text="Add selected operation", command=add).pack(anchor="e", pady=(6, 0))
        populate()

    def _read_settings(self) -> GUISettings:
        mode = self.selection_mode.get()
        sg = parse_space_group(self.space_group_var.get()) if mode == "Space group #" else None
        ops = split_operation_names(self.ops_edit.get("1.0", "end"))
        values = tuple(var.get().strip() for var in self.m_vars)
        if any(x == "" for x in values):
            raise ValueError("All three magnetization components must be specified")
        coords = tuple(v.get().strip() for v in self.coord_vars)
        if any(not x for x in coords) or len(set(coords)) != 3:
            raise ValueError("Enter three distinct, non-empty coordinate labels")
        return GUISettings(
            selection_mode=mode, point_group=self.point_group_var.get(),
            space_group=sg, operations=ops, custom_ops_json=self.custom_json_var.get().strip() or None,
            magnetization=values, shg=self.response.get() == "SHG", coordinates=coords,
        )

    def _run(self):
        if self._running:
            return
        try:
            settings = self._read_settings()
        except Exception as exc:
            messagebox.showerror("Invalid analysis settings", str(exc), parent=self)
            return
        self._running = True
        self.run_button.configure(state="disabled")
        self.status_var.set("Calculating tensor spaces and consistency checks…")
        self.progress.start(12)

        def worker():
            try:
                result = compute(settings)
                self._jobs.put(("success", result))
            except Exception as exc:
                self._jobs.put(("error", (str(exc), traceback.format_exc())))

        threading.Thread(target=worker, daemon=True, name="Route2-analysis").start()
        self.after(80, self._poll)

    def _poll(self):
        try:
            status, data = self._jobs.get_nowait()
        except queue.Empty:
            self.after(80, self._poll)
            return
        self._running = False
        self.progress.stop()
        self.run_button.configure(state="normal")
        if status == "error":
            short, trace = data
            self.status_var.set("Analysis failed · review the settings")
            messagebox.showerror("Route 2 calculation failed", f"{short}\n\nDetails:\n{trace[-1800:]}", parent=self)
            return
        self._result = data
        self._present_result(data)
        for button in (self.export_json_button, self.export_md_button, self.copy_button):
            button.configure(state="normal")
        group = data.classification
        self.status_var.set(f"Completed · {group.label} · {len(group.G0)} operations · "
                            f"Hₘ={len(group.HM)}, Kₘ={len(group.KM)}")
        self.notebook.select(self.pages["Overview"])

    @staticmethod
    def _tree(parent, columns: tuple[str, ...], widths: tuple[int, ...] | None = None):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse")
        vs = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        hs = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        for j, col in enumerate(columns):
            w = widths[j] if widths else (140 if j else 95)
            tree.heading(col, text=col)
            tree.column(col, width=w, minwidth=55, stretch=(col == columns[-1]))
        return tree, vs, hs

    @staticmethod
    def _read_only_text(parent, value: str = "", *, font=("Consolas", 10)):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        text = tk.Text(frame, wrap="none", relief="flat", bg=COLORS["white"],
                       fg=COLORS["text"], font=font, padx=14, pady=12,
                       highlightbackground=COLORS["border"], highlightthickness=1)
        v = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        h = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=v.set, xscrollcommand=h.set)
        text.grid(row=0, column=0, sticky="nsew")
        v.grid(row=0, column=1, sticky="ns")
        h.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        text.insert("1.0", value)
        text.configure(state="disabled")
        return text

    def _present_result(self, result):
        for page in self.pages:
            self._empty_page(page, "")
            for child in self.pages[page].winfo_children():
                child.destroy()
        self._render_overview(result)
        self._render_operations(result)
        for page, tensor in (
            ("Without M", result.without_M), ("Allowed (Hₘ)", result.allowed_M),
            ("Even", result.even), ("Odd", result.odd),
        ):
            self._render_tensor(page, tensor)
        self._render_matrices(result)
        self._render_eigenpairs(result)
        self._read_only_text(self.pages["Text report"], "\n".join(report_lines(result, full=False)))

    def _render_overview(self, result):
        tab = self.pages["Overview"]
        c = result.classification
        top = ttk.Frame(tab, padding=20)
        top.pack(fill="x")
        ttk.Label(top, text=f"{c.label}  ·  M ∥ ({', '.join(str(x) for x in c.Mvec)})",
                  font=("Segoe UI", 15, "bold"), foreground=COLORS["navy"]).pack(anchor="w")
        ttk.Label(top, text="SHG (χᵢⱼₖ = χᵢₖⱼ)" if result.shgDegenerate else "SFG · no intrinsic j↔k permutation",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 0))
        cards = ttk.Frame(tab, padding=(20, 8, 20, 15))
        cards.pack(fill="x")
        counts = [
            ("WITHOUT M", result.without_M), ("ALLOWED · Hₘ", result.allowed_M),
            ("EVEN", result.even), ("ODD", result.odd),
        ]
        for j, (name, space) in enumerate(counts):
            cards.columnconfigure(j, weight=1, uniform="metric")
            box = tk.Frame(cards, bg=COLORS["blue_tint"], highlightbackground=COLORS["border"],
                           highlightthickness=1, padx=15, pady=12)
            box.grid(row=0, column=j, sticky="nsew", padx=(0 if j == 0 else 6, 0))
            tk.Label(box, text=name, bg=COLORS["blue_tint"], fg=COLORS["muted"],
                     font=("Segoe UI", 9, "bold")).pack(anchor="w")
            value = str(space.independent_count) if space is not None else "N/A"
            tk.Label(box, text=value, bg=COLORS["blue_tint"], fg=COLORS["navy"],
                     font=("Segoe UI", 26, "bold")).pack(anchor="w", pady=(4, 0))
            sub = f"{space.nonvanishing_count} nonzero components" if space else "Kₘ is empty"
            tk.Label(box, text=sub, bg=COLORS["blue_tint"], fg=COLORS["muted"],
                     font=("Segoe UI", 9)).pack(anchor="w")
        details = ttk.Frame(tab, padding=(20, 6, 20, 20))
        details.pack(fill="both", expand=True)
        lines = [
            "GROUP CLASSIFICATION", "─" * 65,
            f"Group order: {len(c.G0)}", f"H_M ({len(c.HM)}):  {', '.join(c.names_of('H')) or '(none)'}",
            f"K_M ({len(c.KM)}):  {', '.join(c.names_of('K')) or '(none)'}",
            f"Neither ({len(c.neither)}):  {', '.join(c.names_of('-')) or '(none)'}", "",
            "CONSISTENCY CHECKS", "─" * 65,
        ]
        if result.AK is None:
            lines.extend(["K_M is empty; this direction does not yield a symmetry-based",
                          "magnetization-even / -odd split via Route 2."])
        else:
            lines.extend([
                f"Coset K_M = g₀ H_M: {'PASSED' if c.coset_passed else 'FAILED'}",
                f"Route 1: H_M = EVEN ⊕ ODD: {'PASSED' if result.check_route1 else 'FAILED'}",
                f"Zero-M tensor space ⊆ EVEN: {'PASSED' if result.check_zero_even else 'FAILED'}",
                "", "MAGNETIZATION-ODD COMPONENTS", "─" * 65,
                ", ".join(result.odd.nonvanishing_labels) or "(none)",
            ])
        if c.closure_added:
            lines.extend(["", "CUSTOM GROUP CLOSURE", "─" * 65,
                          "Generated missing operations: " + ", ".join(c.closure_added)])
        self._read_only_text(details, "\n".join(lines), font=("Consolas", 11))

    def _render_operations(self, result):
        tab = self.pages["Operations"]
        ttk.Label(tab, text="Select a row to inspect its 3×3 matrix and axial-vector action.",
                  style="Muted.TLabel").pack(anchor="w", padx=15, pady=12)
        columns = ("Operation", "Set", "det(R)", "M′ = det(R) R M")
        container = ttk.Frame(tab)
        container.pack(fill="both", expand=True, padx=15)
        tree, _, _ = self._tree(container, columns, (185, 80, 80, 260))
        c = result.classification
        for name, r, cls in zip(c.names, c.G0, c.classes):
            mprime = ", ".join(str(x) for x in Mprime(r, c.Mvec))
            tree.insert("", "end", values=(name, cls, str(r.det()), f"({mprime})"))
        ttk.Label(tab, text="OPERATION DETAILS", style="Header.TLabel").pack(
            anchor="w", padx=15, pady=(12, 4))
        preview = tk.Text(tab, height=7, font=("Consolas", 10), bg=COLORS["white"],
                          fg=COLORS["text"], relief="solid", borderwidth=1)
        preview.pack(fill="x", padx=15, pady=(0, 12))
        preview.configure(state="disabled")

        def selected(_):
            if not tree.selection():
                return
            i = tree.index(tree.selection()[0])
            name = c.names[i]
            mat = c.G0[i]
            preview.configure(state="normal")
            preview.delete("1.0", "end")
            preview.insert("1.0", f"{name}  [{c.classes[i]}]\n{sp.pretty(mat, use_unicode=True)}\n{describeOp(mat)}")
            preview.configure(state="disabled")
        tree.bind("<<TreeviewSelect>>", selected)

    def _render_tensor(self, page: str, space):
        if space is None:
            self._empty_page(page, "Kₘ is empty; symmetry alone cannot distinguish even and odd responses.")
            return
        tab = self.pages[page]
        upper = ttk.Frame(tab, padding=14)
        upper.pack(fill="x")
        ttk.Label(upper, text=space.title, style="Header.TLabel").pack(anchor="w")
        ttk.Label(upper, text=(f"{space.nonvanishing_count} nonzero tensor components  ·  "
                                f"{space.independent_count} independent parameters  ·  "
                                "all 27 Cartesian components shown"),
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 0))
        table_frame = ttk.Frame(tab)
        table_frame.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        columns = ("#", "χ component", "Expression", *[f"v{j + 1}" for j in range(len(space.basis))])
        widths = (55, 130, 260, *[80 for _ in space.basis])
        tree, _, _ = self._tree(table_frame, columns, widths)
        for entry in space.eigenvector_table(full=True):
            tree.insert("", "end", values=(entry["position"], entry["component"],
                                                 entry["expression"], *entry["V"]))
        lower = ttk.LabelFrame(tab, text="Independent parameters and linear relationships", padding=10)
        lower.pack(fill="both", expand=False, padx=14, pady=(0, 14))
        items = []
        for param, reps in space.representatives.items():
            items.append(f"{param}:  {', '.join(reps) if reps else '(basis parameter in linear combinations)'}")
        if space.relations:
            items.extend(["", "Other linear combinations:"])
            for rel in space.relations:
                items.append(f"{', '.join(rel['components'])} = {rel['expression']}")
        if not items:
            items = ["All tensor components vanish by symmetry."]
        content = tk.Text(lower, height=min(10, max(3, len(items) + 1)), wrap="word",
                          bg=COLORS["white"], font=("Consolas", 10), relief="flat", padx=8, pady=5)
        content.pack(fill="both", expand=True)
        content.insert("1.0", "\n".join(items))
        content.configure(state="disabled")

    def _render_matrices(self, result):
        tab = self.pages["Matrices"]
        bar = ttk.Frame(tab, padding=12)
        bar.pack(fill="x")
        matrix_var = tk.StringVar(value="A₀  · group average")
        values = ["A₀  · group average", "Aᴴ  · Hₘ average"]
        if result.AK is not None:
            values.append("Aᴷ  · Kₘ average (Route 2)")
        ttk.Label(bar, text="Composite rank-3 action").pack(side="left", padx=(0, 12))
        combo = ttk.Combobox(bar, textvariable=matrix_var, values=values, state="readonly", width=35)
        combo.pack(side="left")
        ttk.Label(tab, text="Exact 27×27 matrix · scroll horizontally to inspect columns",
                  style="Muted.TLabel").pack(anchor="w", padx=15, pady=(0, 7))
        text = self._read_only_text(tab, font=("Consolas", 9))

        def update(_=None):
            choice = matrix_var.get()
            matrix = result.A0 if choice.startswith("A₀") else result.AH if choice.startswith("Aᴴ") else result.AK
            text.configure(state="normal")
            text.delete("1.0", "end")
            if matrix is not None:
                text.insert("1.0", sp.pretty(matrix, use_unicode=True, num_columns=20000))
            text.configure(state="disabled")
        combo.bind("<<ComboboxSelected>>", update)
        update()

    def _render_eigenpairs(self, result):
        tab = self.pages["Eigenpairs"]
        if result.AK is None:
            self._empty_page("Eigenpairs", "No Kₘ operation: Aᴷ has not been defined.")
            return
        ttk.Label(tab, text="Numerical eigensystem of Aᴷ · eigenvectors appear as columns v1…v27",
                  style="Muted.TLabel").pack(anchor="w", padx=15, pady=(13, 9))
        # Calculate NumPy eigensystem only when displaying the result.  It is a
        # numerical decomposition; exact symbolic subspaces appear in tensor tabs.
        eigenvalues, eigenvectors = result.numerical_eigensystem()
        labels = ("Cartesian χ", *[f"v{k + 1}" for k in range(27)])
        frame = ttk.Frame(tab)
        frame.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        tree, _, _ = self._tree(frame, labels, (130, *[110 for _ in range(27)]))
        notes = tk.Text(tab, height=5, font=("Consolas", 10), wrap="word",
                        bg=COLORS["white"], padx=10, pady=7, relief="solid", borderwidth=1)
        notes.pack(fill="x", padx=14, pady=(0, 12))
        notes.insert("1.0", "Eigenvalues: " + ", ".join(f"{x:.5g}" for x in eigenvalues) + "\n\n" +
                     "Columns v1 through v27 correspond to the eigenvalues in the same order.\n" +
                     "The eigenvector bases may differ from Mathematica but span the same spaces.")
        notes.configure(state="disabled")
        for row, label in enumerate(result.without_M.labels):
            vals = [f"{x.real:.5g}" if abs(x.imag) < 1e-9 else f"{x:.4g}" for x in eigenvectors[row, :]]
            tree.insert("", "end", values=(label, *vals))
        # The full eigenvalue list is also in the report export.

    def _save_json(self):
        if self._result is None:
            return
        path = filedialog.asksaveasfilename(parent=self, title="Export all Route 2 data",
                                             initialfile="NPEV_Route2_results.json", defaultextension=".json",
                                             filetypes=[("JSON", "*.json")])
        if path:
            try:
                export_json(self._result, path)
                self.status_var.set(f"Saved JSON: {path}")
            except Exception as exc:
                messagebox.showerror("Export failed", str(exc), parent=self)

    def _save_md(self):
        if self._result is None:
            return
        path = filedialog.asksaveasfilename(parent=self, title="Export full analysis report",
                                             initialfile="NPEV_Route2_report.md", defaultextension=".md",
                                             filetypes=[("Markdown", "*.md")])
        if path:
            try:
                export_md(self._result, path, full=True)
                self.status_var.set(f"Saved Markdown report: {path}")
            except Exception as exc:
                messagebox.showerror("Export failed", str(exc), parent=self)

    def _copy_summary(self):
        if self._result is None:
            return
        self.clipboard_clear()
        self.clipboard_append("\n".join(report_lines(self._result, full=False)))
        self.update()
        self.status_var.set("Copied summary to clipboard")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    app = Route2App()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
