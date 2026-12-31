# Molecular Hydrogen and Helium

The [assignment PDF](molecular_hydrogen_homework.pdf) has three problems:

1. **`hf_v1`: unrestricted Hartree–Fock.** Turn the HW2 matrix elements and Slater–Condon rules into density matrices, Fock matrices, and a self-consistent algorithm.
2. **Helium.** Optimize three unknown Gaussian exponents in an outer numerical search, converging UHF at each trial.
3. **Molecular hydrogen.** Use the supplied solver to find the ground electronic energy within UHF, plot the total Born–Oppenheimer potential, refine the bond length, estimate vibrational and rotational constants, and compare with a triplet separation scan.

The H₂ basis uses three prescribed radial exponents per shell, shared by
all Cartesian components of that shell on both atoms:

| Shell | Exponents (bohr⁻²) |
| --- | --- |
| `s` | 0.30, 1.20, 4.80 |
| `p` | 0.40, 1.60, 6.40 |

Each Cartesian component has three independent primitives, giving **24 spatial
functions**. The helium basis has exactly **three `s` primitives** centered on
its nucleus; their exponents are optimized.
These are uncontracted bases: SCF determines each primitive's weight.
Both ground-state calculations use one electron of each spin and a single
determinant; the triplet scan uses two up-spin electrons.

## Notebook and runners

Install [requirements.txt](requirements.txt) in your Python environment, then
run these commands from `Problem Set 3`:

```bash
python -m pip install -r requirements.txt
jupyter lab hf_v1.ipynb
```

The [combined HW3 notebook](hf_v1.ipynb) has a shared setup cell and two sections:

- **Helium:** optimize log-exponents from three starts, plot the energy history, and verify the best result with tighter SCF tolerances.
- **Molecular hydrogen:** compare initial guesses, scan the potential, refine its minimum, calculate the vibrational and rotational constants, and compare the triplet curve.

The notebook constructs nuclei, Gaussian primitives, and occupations in its
own cells. It calls `build_integrals`, `make_initial_guess`, and `run_hf`
directly, with visible loops over initial guesses and separations. Helium's
`evaluate_helium` function is defined in the notebook and rebuilds the basis
and integrals at each exponent trial. Neither section imports a species handler.

The separate species runners remain available from the terminal:

```bash
python molecular_hydrogen_hf_v1.py --distance 1.4
python helium_hf_v1.py --exponents 0.30 1.20 4.80
```

UHF remains the default. In the notebook, set `RHF = True` in shared setup
and rerun the relevant section for closed-shell RHF. The underlying call is:

```python
result = run_hf(integrals, problem.occupations, settings, rhf=True)
```

The same keyword works with `run_hf`, `run_problem`, `calculate_helium`, and
`helium_energy`. Add `--rhf` to either terminal command. RHF requires
paired occupations and keeps both spins in identical spatial orbitals.
The notebook's triplet scan always uses UHF.

The helium command evaluates one trial; the notebook performs the outer
optimization. Version 1 follows the HW2 sums directly. H₂'s full 24-function
ERI array has 331,776 entries, but permutation symmetry reduces the
number of integral evaluations to **45,150**. Each value fills all equivalent
entries, preserving the existing Fock sums and memory layout. Each geometry
can still be slow. For a quick
installation check, use `python molecular_hydrogen_hf_v1.py --basis s --exponents 0.30`.
Use the prescribed `sp` basis for the assignment results.

Overlap, kinetic, and per-nucleus attraction matrices also reuse symmetry:
only one triangle is evaluated, then mirrored. For 24 functions, each matrix
uses 300 pair evaluations instead of 576. No parity-based skipping is used.

## Watching progress

The notebook and command-line runners display integral-assembly progress
(completed unique ERIs, percentage, and elapsed seconds) and SCF convergence updates
(iteration, total energy, energy/density changes, and residual). Integral
messages are limited to about one every five seconds, plus start/completion;
the ERI percentage measures unique evaluations completed, not time remaining.

In the notebook, set `PROGRESS = None` to hide solver updates. Helium's outer
search reports every ten trials and any failures; set `HE_INNER_PROGRESS =
PROGRESS` to see the inner SCF details for every trial. Terminal runners accept
`--quiet` to hide progress while retaining the final results.

Python callers can pass `progress=print_progress` from `hf_v1.handlers` to
`calculate_hydrogen`, `calculate_helium`, or `helium_energy`. A custom callback
such as `messages.append` can collect the same updates instead of printing them.

## Code and design

The [hf_v1 package](hf_v1/) contains the physical input classes, Gaussian
integrals, SCF routine, and shared [handlers](hf_v1/handlers.py).
[molecular_hydrogen_hf_v1.py](molecular_hydrogen_hf_v1.py) and
[helium_hf_v1.py](helium_hf_v1.py) provide species-specific calculation functions
and command-line interfaces. Later assignments will develop new solver versions.

The [software design document](HF_V1_DESIGN.md) explains each class's
attributes, methods, and responsibilities, the major algorithms, and data
lifetime. Open [the browser version](HF_V1_DESIGN.html) for formatted equations
and a contents sidebar. The [mathematical notes](HF_V1_MATH_NOTES.md) connect
the implementation to HW2. The browser's text and equations work offline;
the Mermaid diagram needs internet access to load its renderer.

## Checks and rebuilding

From this directory:

```bash
python -m unittest discover -s tests -v
bash ../scripts/build_problem_set_3_pdf.sh
bash ../scripts/build_hf_v1_design_html.sh
open HF_V1_DESIGN.html
```

Edit the [LaTeX source](molecular_hydrogen_homework.tex) to change the assignment.
The unit tests check the full basis construction and overlap matrices; they
do not run the full 24-function potential-energy scan.
