# Pure Angular Momentum and Gaussian Basis Optimization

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
calculation and plotting parts of Problems 7, 8, and 9. It deliberately does
not contain completed function calls; inspect the function signatures and
docstrings in the starter module.

There is no `main()` driver in the starter. Implement reusable functions in
`hydrogen_gto_starter.py` and use the notebook to run the calculations.

Problem 7 develops the one-through-four primitive hydrogen study and the four
core figures. Problem 8 extends the calculation through six primitives and adds
overlap-matrix stability diagnostics based on `cond(S)` and the smallest overlap
eigenvalue. Problem 9 is an optional spin-orbit extension in a one-electron
`p` shell.

Optimization is done in `log(alpha)` and the coefficients are found from the
symmetric generalized eigenvalue problem `H c = E S c`.

## Compiling the assignment source

```bash
pdflatex gto_hydrogen_homework.tex
pdflatex gto_hydrogen_homework.tex
```

The second pass resolves PDF bookmarks and cross-document metadata.
