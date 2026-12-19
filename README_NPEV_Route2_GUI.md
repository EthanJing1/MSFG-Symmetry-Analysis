# NPEV χ(2) magnetization Route 2 — Desktop GUI

This interface reuses `NPEV_chi2_Magnetization_Route2.py`, the Python port of the Mathematica notebook. The calculations are performed by that module; the GUI only collects inputs, displays results, and calls its export functions.

## Start (Windows / macOS / Linux)

Keep all the files from the ZIP in one folder and install Python 3.10+ with Tkinter (usually included with standard Windows Python), then run:

```sh
python -m pip install -r NPEV_Route2_requirements.txt
python NPEV_Route2_GUI.py
```

On Windows, you can also double-click `Launch_NPEV_GUI.bat` **after** installing dependencies. If you have multiple Python versions, use the same interpreter for the installation and launch.

## Input modes

* **Point group:** Choose from the 34 presets in the Mathematica port, including C4v, D3h, C3v, Td, Oh, and approximate C∞ groups.
* **Space group #:** Select or type an International space-group number from **1–230**. The GUI automatically maps it to its crystallographic point group (for instance, **No. 99 P4mm → C4v**, **No. 187 P-6m2 → D3h**). The original backend has no named C3i preset, so Nos. 147–148 are generated from C3z plus inversion.
* **Custom operations:** Enter symmetry operation names separated by commas, semicolons, or newlines. Names such as `C3[1,1,1]` work. Use **Browse operation library** to inspect matrices, and optionally load a JSON dictionary of custom operations (named 3×3 matrices). The backend builds the finite group closure when necessary.

Select the axial magnetization vector `M = (Mx, My, Mz)` from presets or edit individual components. Pick SFG (default) or SHG with the intrinsic last-two-indices permutation constraint. The coordinate names can also be changed.

## Results

* **Overview:** Group order, H_M / K_M / neither, tensor counts, odd components and checks.
* **Operations:** Operation name, class, determinant, transformed magnetization and 3×3 matrix.
* **Without M / Allowed (H_M) / Even / Odd:** all 27 Cartesian components, exact symbolic tensor expressions, basis vectors, and relationships.
* **Matrices:** exact 27×27 group, H_M and K_M averages.
* **Eigenpairs:** numerical eigenvalues and 27 eigenvectors of the K_M composite matrix.
* **Text report:** detailed analysis in a copyable format.

The export buttons write **full JSON data** or a **full Markdown report**, including matrices and eigenvectors.

## Important scientific distinction: point groups vs space groups

A **space group** contains translations and may include screw axes and glide planes. The **underlying notebook only implements 3×3 orthogonal point operations** on a spatially uniform, Cartesian χ(2) tensor. Thus selecting a space group is a convenient route to its **crystallographic point group**. It is *not* a full crystallographic space-group analysis; it ignores fractional translations, origin/setting, atomic-site symmetry, finite wave vectors, and the transformation between crystallographic and the backend's Cartesian coordinates. For orientations different from the chosen Cartesian convention, supply suitably transformed operations under **Custom operations**.

For the notebook's standard, spatially uniform electric-dipole χ(2) selection rules, the point group is the relevant symmetry input.

## Requirements and validation

* Python >= 3.10, NumPy >= 1.24, SymPy >= 1.12, Tkinter.
* The GUI is tested headlessly with a virtual X display on Linux, including a full run and result-tab rendering. Computation was checked with point-group C4v, SG 99, SG 147, and custom operation/SHG inputs.
* The Mathematica/Route 2 eigenvector *basis* may differ but the allowed tensor spaces are basis-independent.
