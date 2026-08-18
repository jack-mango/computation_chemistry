# Pure Angular Momentum and Gaussian Basis Optimization

- Author: Jack Mango
- Affiliation: Graduate Student, Harvard University
- Email: [jackmango@g.harvard.edu](mailto:jackmango@g.harvard.edu)
- GitHub: [jack-mango](https://github.com/jack-mango)
- Updated: August 18, 2026

Student package for a derivation-and-coding homework in computational chemistry.

## Files

- `gto_hydrogen_homework.pdf`: formatted assignment.
- `gto_hydrogen_homework.tex`: editable LaTeX source.
- `hydrogen_gto_starter.py`: Python starter containing the required `TODO` functions.
- `hydrogen_gto_exploration.ipynb`: Jupyter workspace for calculations and figures.
- `environment.yml`: Conda environment for the coding portion.

## Quick setup with Conda

From this directory, run:

```bash
conda env create -f environment.yml
conda activate gto-hydrogen
jupyter lab
```

Then open `hydrogen_gto_exploration.ipynb`. The notebook imports
`hydrogen_gto_starter.py` and provides skeleton cells corresponding to the
calculation and plotting parts of Problem 6, plus a scaffold for the code-facing
part of Problem 7e. The workflow prompts are already laid out there, but the
chemistry-facing `TODO` functions still need to be implemented in the starter
module. Inspect the function signatures and docstrings there as you work.

There is no `main()` driver in the starter. Implement reusable functions in
`hydrogen_gto_starter.py` and use the notebook to run the calculations.

Problem 6 develops the one-through-six primitive hydrogen study, including the
core figures and overlap-matrix stability diagnostics based on the smallest
overlap eigenvalue `lambda_min(S)` and the overlap-matrix condition number
`cond(S)`, and it now also includes the near-linear-dependence experiment.
Problem 7 is a required follow-up: first derive the general same-`l` Gaussian
overlap, kinetic, and nuclear-attraction matrix elements together with the
normalization constant, then extend the code to compare the hydrogen `2s` and
`2p` energies in fixed-`l` Gaussian subspaces, plot the two energy sequences,
and comment on how the finite-basis results compare with the exact hydrogenic
Schroedinger prediction `E_2s = E_2p = -1/8 hartree`.

Optimization is done in `log(alpha)` and the coefficients are found from the
symmetric generalized eigenvalue problem `H c = E S c`, where `H` is the
Hamiltonian matrix and `S` is the overlap matrix.

## Compiling the assignment source

```bash
bash ../scripts/build_problem_set_1_pdf.sh
```

This uses `latexmk` with a temporary output directory, so auxiliary `.aux`,
`.log`, `.out`, and related files do not clutter the assignment folder.
