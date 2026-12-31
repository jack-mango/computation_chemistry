# Computational Chemistry Assignments

- Author: Jack Mango
- Affiliation: Graduate Student, Harvard University
- Email: [jackmango@g.harvard.edu](mailto:jackmango@g.harvard.edu)
- GitHub: [jack-mango](https://github.com/jack-mango)
- Updated: December 31, 2026

This repository follows the *Essentials of Computational Chemistry* textbook and is organized as a teaching workspace for learning core ideas in computational chemistry. The goal is to help the learner build intuition, implement numerical methods, and connect computational results to chemical meaning.

## Purpose

The assignments in this repository are designed to teach the user about computational chemistry through a sequence of guided problems and coding exercises.

## Current Assignments

1. **[Assignment 1: Angular Momentum and Gaussian Basis Optimization](<Problem Set 1/>)** — Study angular-momentum sectors, derive Gaussian matrix elements, and optimize Gaussian basis functions for hydrogen, including comparisons of the 2s and 2p states.

2. **[Assignment 2: Matrix Elements and Recurrence Relations](<Problem Set 2/>)** — Derive overlap, kinetic, nuclear-attraction, and electron-repulsion integrals; develop Boys-function recurrence relations; and prove the many-electron Slater–Condon rules, including spin and exchange.

3. **[Assignment 3: Hartree–Fock, Helium, and Molecular Hydrogen](<Problem Set 3/README.md>)** — Derive the Fock matrix, total energy, and overlap transformation, then complete the `hf_v1` coding exercise. Use the combined notebook to optimize helium’s Gaussian exponents and study total spin, followed by molecular hydrogen’s potential-energy curve, bond length, vibrational and rotational constants, and triplet state.

## Current Code and Materials

Assignment 3 includes a [student notebook](<Problem Set 3/hf_v1.ipynb>) and a [student `hf_v1` package](<Problem Set 3/hf_v1/>) with five TODOs in `scf.py`. Students complete the orbital transformation, eigenproblem, occupations, density matrices, and Fock matrices, then run the supplied tests. The student solver is intentionally incomplete until those TODOs are filled in.

A separate [completed solution](<Problem Set 3/completed_solution/>) preserves the working notebook and solver for reference. The solver uses UHF by default and supports closed-shell RHF with `rhf=True`. It reuses integral symmetry and reports integral-assembly and SCF progress.

The [software design document](<Problem Set 3/HF_V1_DESIGN.md>), [mathematical notes](<Problem Set 3/HF_V1_MATH_NOTES.md>), and [tests](<Problem Set 3/tests/>) accompany the implementation. Each assignment includes its LaTeX source and PDF; build scripts are in [scripts](scripts/). See the [Assignment 3 README](<Problem Set 3/README.md>) for setup and execution instructions.

## Planned Assignment

### Assignment 4: Hartree–Fock Optimization

Improve the computational efficiency and SCF convergence of the Hartree–Fock implementation developed in Assignment 3. This assignment is planned and has not yet been implemented.
