# hf_v1 software design

This document describes the organization of the Python implementation: what
each class stores, which operations it provides, and how the main algorithms
use those objects. The structure follows the classes/data structures,
algorithms, and persistence sections of the
[CS 61B Gitlet design-document guide](https://sp21.datastructur.es/materials/proj/proj2/design.html).
The detailed HW2 derivations and numerical examples are in
[HF_V1_MATH_NOTES.md](HF_V1_MATH_NOTES.md).

The program takes a nuclear geometry, a Gaussian basis, and orbital
occupations. It computes matrix elements, iterates the Hartree–Fock equations,
and returns the resulting energy and orbitals. UHF is the default; the
keyword `rhf=True` selects closed-shell RHF.

## 1. Classes and data structures

### Organization and shared conventions

| File | Responsibility |
| --- | --- |
| [hf_v1/model.py](hf_v1/model.py) | Represent and validate the physical inputs. |
| [hf_v1/integrals.py](hf_v1/integrals.py) | Resolve basis centers and compute scalar integrals and arrays. |
| [hf_v1/scf.py](hf_v1/scf.py) | Represent solver settings/results and implement the SCF algorithm. |
| [hf_v1/__init__.py](hf_v1/__init__.py) | Export the main classes and functions for callers. |
| [hf_v1/handlers.py](hf_v1/handlers.py) | Support the standalone runners: build species inputs, reuse integrals across guesses, select converged results, convert rotational constants, and share CLI/reporting utilities. |
| [molecular_hydrogen_hf_v1.py](molecular_hydrogen_hf_v1.py) | Expose `calculate_hydrogen` and run H₂ geometries from the command line. |
| [helium_hf_v1.py](helium_hf_v1.py) | Expose `calculate_helium` and the `helium_energy` objective; run one exponent trial from the command line. |
| [hf_v1.ipynb](hf_v1.ipynb) | Construct physical inputs and call the core integral/SCF functions directly for the H₂ scans and helium exponent optimization. |

All eleven classes below are frozen Python dataclasses. Python generates
constructors from their declared fields. A class's `__post_init__()` runs
immediately after construction to validate or normalize its inputs, where
present. Properties are computed on access rather than stored separately.
There are no class-level static variables; shared constants belong to modules.

Freezing prevents rebinding a field. It does not automatically freeze a
NumPy array stored in that field: `build_integrals` explicitly marks its
arrays read-only, while arrays in `SCFResult` remain mutable.

Shared conventions:

- Positions use bohr, exponents use bohr⁻², and energies use hartree.
- `Vector3` means a tuple of three floats; `Powers` means three nonnegative
  integer Cartesian powers. Both are type aliases in `model.py`.
- `M` below is the number of spatial basis functions. Basis tuple order
  determines every matrix's row/column order.
- Spin axis `0` means up and `1` means down. An orbital coefficient array
  has shape `(2, M, M)`, indexed by spin, basis function, and molecular orbital.
- All numerical arrays are real. Occupations refer to molecular orbitals,
  not Gaussian primitives or atoms.

### `Nucleus` — one nuclear charge and position

Defined in `model.py`. Owned by a `Molecule` through its `nuclei` tuple.

| Attribute | Type | Purpose |
| --- | --- | --- |
| `charge` | `int` | Positive nuclear charge in atomic units. |
| `position_bohr` | `Vector3` | Nuclear coordinates. |

**Methods**

- `__post_init__()` validates a positive integer charge and three finite
  coordinates, converting the coordinates to a tuple of floats.
- `from_angstrom(charge, position)` is a class method returning a new
  `Nucleus` after dividing the coordinates by `BOHR_TO_ANGSTROM`.

### `Molecule` — fixed nuclear geometry

Defined in `model.py`. Contains nuclei, independently of basis functions
and electron occupations, so the same geometry can be used for different
basis sets or charge states.

| Attribute | Type | Purpose |
| --- | --- | --- |
| `nuclei` | `tuple[Nucleus, ...]` | Ordered collection of nuclei. Its indices identify atom-attached basis centers. |

**Methods and properties**

- `__post_init__()` converts the input sequence to a tuple and requires a
  nonempty collection of `Nucleus` objects with distinct positions.
- `n_nuclei` returns `len(nuclei)`.
- `total_nuclear_charge` sums the nuclear charges.
- `nuclear_repulsion` sums `Z_A * Z_B / distance(A, B)` over each unordered
  pair once. A one-nucleus molecule returns zero.

Counts and nuclear repulsion are derived properties, avoiding separate stored
values that could disagree with the geometry.

### `Center` — how a primitive gets its position

Defined in `model.py`. A basis function can follow a nucleus or stay at a
specified point in space.

| Attribute | Type/default | Purpose |
| --- | --- | --- |
| `atom_index` | `int` or `None`; default `None` | Index into `Molecule.nuclei` for an attached center. |
| `position_bohr` | `Vector3` or `None`; default `None` | Coordinates for an independent center. |

**Methods**

- `__post_init__()` requires exactly one of the two fields. It validates a
  nonnegative atom index or three finite coordinates.
- `on_atom(index)` is a class method constructing an attached center.
- `fixed(position_bohr)` is a class method constructing an independent center.
- `resolve(molecule)` returns the actual coordinate tuple. For an attachment,
  it looks up `molecule.nuclei[atom_index]` and rejects a missing atom.

A `Center` stores an index rather than a `Nucleus` object. Therefore the same
basis specification can be resolved against successive molecular geometries.
A fixed center keeps its coordinates when the nuclei move.

### `PrimitiveGaussian` — a spatial basis specification

Defined in `model.py`. Stores enough information to specify one normalized
Cartesian Gaussian primitive. It does not store an electron or an occupation.

| Attribute | Type/default | Purpose |
| --- | --- | --- |
| `exponent` | `float` | Positive radial exponent. |
| `center` | `Center` | Describes where the primitive is placed. |
| `powers` | `Powers`; default `(0, 0, 0)` | Cartesian polynomial powers: `(1,0,0)` denotes `p_x`, for example. |

**Method**

- `__post_init__()` requires a positive finite exponent, a `Center`, and three
  nonnegative integer powers. It normalizes the exponent and powers to their
  stored types.

Three exponents for the same center and powers produce three distinct
`PrimitiveGaussian` objects. Their molecular-orbital coefficients vary
independently; the implementation has no contraction-coefficient field.

### `Occupations` — electron numbers and orbital selection

Defined in `model.py`. Separates the occupation rule from the basis and the
orbital coefficients that SCF will determine.

| Attribute | Type/default | Purpose |
| --- | --- | --- |
| `n_up` | `int` | Number of up-spin electrons. |
| `n_down` | `int` | Number of down-spin electrons. |
| `up_indices` | `tuple[int, ...]` or `None`; default `None` | Explicit occupied up-spin orbital indices, if supplied. |
| `down_indices` | `tuple[int, ...]` or `None`; default `None` | Explicit occupied down-spin orbital indices, if supplied. |

**Methods and properties**

- `__post_init__()` validates nonnegative counts. Each explicit index list
  must contain the corresponding number of distinct nonnegative indices;
  it is stored as a sorted tuple.
- `n_electrons` returns `n_up + n_down`.
- `m_s` returns `(n_up - n_down) / 2`.
- `indices(spin, rank)` returns the occupied indices for that spin. If the
  list is `None`, it selects `range(n_spin)`. It rejects an invalid spin or
  an occupation that does not fit in `rank` orbitals.

`rank` is the number of available orbitals; the current solver retains the
whole independent basis, so it equals `M`. Indices select positions in the
energy-ordered orbital list after each diagonalization. They do not track
orbital character when levels cross.

### `HFProblem` — complete input to one calculation

Defined in `model.py`. Groups the three physical input components without
performing the integral calculation or running SCF.

| Attribute | Type | Purpose |
| --- | --- | --- |
| `molecule` | `Molecule` | Nuclear charges and geometry. |
| `basis` | `tuple[PrimitiveGaussian, ...]` | Ordered spatial basis specification. |
| `occupations` | `Occupations` | Electron counts and occupation policy. |

**Methods and properties**

- `__post_init__()` requires a nonempty basis of primitives, resolves every
  center to check its validity, and checks that both spin populations fit
  the basis. It stores the basis as a tuple.
- `n_basis` returns `len(basis)`.
- `molecular_charge` subtracts the electron count from total nuclear charge.

This class is an input container. Calling code passes its geometry and basis
into `build_integrals`, then its occupations into `run_hf`.

### `Gaussian` — a primitive resolved for one geometry

Defined in `integrals.py`. This is the numerical representation used by the
scalar integral functions.

| Attribute | Type | Purpose |
| --- | --- | --- |
| `exponent` | `float` | Radial exponent. |
| `powers` | `Powers` | Cartesian powers. |
| `center` | `Vector3` | Actual coordinates, already resolved from a `Center`. |

**Property**

- `normalization` computes the positive Cartesian Gaussian normalization
  constant from the exponent and powers, using the HW2 formula.

`Gaussian` has no custom validation method; `resolve_basis` normally creates
it from validated inputs. The kinetic-energy routine also creates temporary
instances with raised or lowered powers. Separating it from `PrimitiveGaussian`
lets integral helpers operate on numerical coordinates without knowing about
atom indices or the molecule container.

### `Integrals` — fixed arrays consumed by SCF

Defined in `integrals.py`. Produced by `build_integrals`; shared by all
iterations and by calculations with different guesses or occupations for
the same geometry and basis.

| Attribute | Type/shape | Purpose |
| --- | --- | --- |
| `S` | `ndarray (M,M)` | Overlap matrix. |
| `T` | `ndarray (M,M)` | Kinetic-energy matrix. |
| `V_by_nucleus` | `ndarray (n_nuclei,M,M)` | Attraction contribution of each nucleus. |
| `V` | `ndarray (M,M)` | Sum over `V_by_nucleus`'s first axis. |
| `h` | `ndarray (M,M)` | Electronic one-body matrix, `T + V`. |
| `eri` | `ndarray (M,M,M,M)` | Chemistry-order electron-repulsion integrals, `(mu nu | lam kap)`. |
| `E_NN` | `float` | Nuclear-repulsion energy. |

**Methods:** no custom methods. This is a result container. Its builder
computes and stores `V` and `h` and marks all arrays read-only. `E_NN` is kept
separate from `h` because it is a constant for the whole molecule, added once
to the total energy.

### `SCFSettings` — iteration controls

Defined in `scf.py`. Passed separately from the physical inputs so numerical
settings can change without rebuilding integrals.

| Attribute | Type/default | Purpose |
| --- | --- | --- |
| `max_iterations` | `int = 200` | Maximum orbital-update steps. |
| `energy_tolerance` | `float = 1e-10` | Required absolute total-energy change. |
| `density_tolerance` | `float = 1e-8` | Required largest absolute density-entry change. |
| `residual_tolerance` | `float = 1e-8` | Required largest absolute SCF residual entry. |
| `damping` | `float = 0.0` | Fraction of the previous input density retained for the next Fock build. |

**Method**

- `__post_init__()` requires a positive integer iteration limit, positive
  finite tolerances, and `0 <= damping < 1`.

### `SCFIteration` — one convergence-history entry

Defined in `scf.py`. Created after each orbital update.

| Attribute | Type | Purpose |
| --- | --- | --- |
| `iteration` | `int` | Step number, starting at one. |
| `energy` | `float` | Total energy of this step's orbital density. |
| `energy_change` | `float` | Absolute energy change from the previous step or initial state. |
| `density_change` | `float` | Largest absolute change across both spin-density arrays. |
| `residual` | `float` | Largest absolute entry across both SCF residual matrices. |

**Methods:** no custom methods. The solver appends these records to a local
list and converts that list to a tuple in the final result.

### `SCFResult` — output of an SCF attempt

Defined in `scf.py`. Returned on convergence or when the iteration limit is
reached. It contains the last orbital state, rather than only its energy.

| Attribute | Type/shape | Purpose |
| --- | --- | --- |
| `converged` | `bool` | Whether all three convergence criteria passed. |
| `message` | `str` | Convergence or iteration-limit description. |
| `energy` | `float` | Electronic energy plus nuclear repulsion. |
| `electronic_energy` | `float` | `energy - E_NN`. |
| `coefficients` | `ndarray (2,M,M)` | Spatial molecular-orbital coefficients for each spin. |
| `densities` | `ndarray (2,M,M)` | Densities built from those coefficients and occupations. |
| `fock` | `ndarray (2,M,M)` | Fock matrices rebuilt from the returned densities. |
| `orbital_energies` | `ndarray (2,M)` | Diagonal entries of `C.T @ F @ C` in each spin sector. |
| `occupations` | `ndarray (2,M)` | Zero/one orbital occupations, not an `Occupations` object. |
| `spin_squared` | `float` | Expectation value of total spin squared for the determinant. |
| `history` | `tuple[SCFIteration, ...]` | Diagnostics for every completed update. |

**Methods:** no custom methods. `build_scf_result`, called by `run_hf`, constructs this object. Its energy,
Fock matrices, densities, and coefficients describe the same final state.
If convergence failed, `orbital_energies` are expectation values and need not
be eigenvalues of the final Fock matrices.

### Module constants and local data structures

| Name/location | Purpose |
| --- | --- |
| `BOHR_TO_ANGSTROM` in `model.py` | Coordinate conversion constant, `0.529177210903`. |
| `DEFAULT_EXPONENTS` in `handlers.py` | Tuple `(0.30, 1.20, 4.80)` used as helium's initial exponent guess and the generic basis builder's default. |
| `DEFAULT_H2_EXPONENTS` in `handlers.py` | Shell mapping: `s: (0.30, 1.20, 4.80)`, `p: (0.40, 1.60, 6.40)`, `d: (0.50, 2.00, 8.00)` for the optional `spd` extension. The assignment uses only `s` and `p`. All components of a shell share its triple. |
| `SHELL_POWERS` in `handlers.py` | Dictionary mapping `s`, `p`, and `d` to tuples of Cartesian powers; respectively 1, 3, and 6 functions. |
| Gaussian product coefficients in `integrals.py` | Tuple of three one-dimensional NumPy arrays, one polynomial expansion per axis. |
| `C`, `P`, `F`, `P_input` in `run_hf` | Local arrays for orbital coefficients, orbital densities, matching Fock matrices, and the possibly damped density used for the next update. |

The solver has no global mutable SCF state, integral cache, or saved geometry.
The notebook’s H₂ section keeps completed scalar results in its own `energy_records` dictionary.

## 2. Major algorithms and function interfaces

Numerical operations are standalone module functions. They consume the data
classes above; there is no separate solver class with hidden iteration state.

```mermaid
flowchart TD
    EX["Notebook hydrogen_inputs: construct HFProblem"] --> HP["HFProblem: Molecule + basis + Occupations"]
    HP --> BI["build_integrals: geometry and basis"]
    BI --> IN["Integrals: S, T, V, h, eri, E_NN"]
    IN --> GU["make_initial_guess: initial coefficients"]
    IN --> SC["run_hf: iterate orbital state"]
    HP --> OC["Occupations"]
    OC --> GU
    OC --> SC
    GU --> SC
    ST["SCFSettings"] --> SC
    SC --> OUT["SCFResult and SCFIteration history"]
```

### Constructing molecular and atomic inputs

`hydrogen_molecule(R, basis_name="sp", exponents=None)` in
`handlers.py` returns an `HFProblem`:

1. Require a positive finite separation and create unit-charge nuclei at
   `(0,0,-R/2)` and `(0,0,+R/2)`.
2. Resolve `exponents=None` to `DEFAULT_H2_EXPONENTS`. Call `atomic_basis`,
   which accepts either a shell-to-exponents mapping or a shared sequence.
   It validates positive, finite, distinct exponents within every requested
   shell, then loops over atom, shell, Cartesian powers, and that shell's
   exponents, attaching a `PrimitiveGaussian` for each combination.
3. Set `Occupations(n_up=1, n_down=1)` and construct `HFProblem`.

The H₂ defaults give **24 spatial functions** using only `s` and `p` shells.
They have separate triples, shared by all components within each shell on both
atoms. Selecting `s` gives 6 functions; the optional `spd` extension gives 60. All primitives have
independent orbital coefficients. The CLI `--exponents` option overrides
these defaults with one radial set shared by all requested shells.

`helium_atom(basis_name="s", exponents=DEFAULT_EXPONENTS)` instead creates a
single charge-2 nucleus at the origin, with one up and one down electron.
The helium application uses exactly **three s primitives**. Its exponents
are trial values to optimize, while the H₂ assignment fixes the exponents.

### Standalone species handlers and result selection

These interfaces support the command-line runners and other Python callers.
The notebook uses the core functions directly instead of importing handlers.

`run_problem(problem, rotations=(0.0,), settings=None, progress=None, *, rhf=False)` builds the integrals
once, then calls `make_initial_guess` and `run_hf` for each rotation. It
returns `(integrals, results)`, retaining every attempt's convergence status.
`lowest_converged(results)` selects the lowest finite converged energy, or
raises `RuntimeError` if there is none. This compares the supplied guesses;
it does not prove a global minimum.

`calculate_hydrogen(R, settings=None, rotations=(0.0, 0.3), basis_name="sp",
exponents=None, progress=None, *, rhf=False)` constructs H₂ and delegates to `run_problem`.
In UHF, the two rotations seed symmetric and spin-asymmetric guesses.
In RHF, each rotation is applied equally to both spins.
`calculate_helium(exponents, settings=None, progress=None, *, rhf=False)` enforces exactly three exponents,
constructs an s-only helium input, and runs the symmetric initial guess.
`helium_energy(exponents, settings=None, progress=None, *, rhf=False)` returns its converged energy for
use as an optimization objective. Invalid inputs raise `ValueError` and
failure to converge raises `RuntimeError`.

Each runner's `main(argv=None)` parses its species inputs and solver settings,
then reports energies, electron counts, spin diagnostics, and convergence.
Exit status is 0 when all attempts converge, 1 on SCF nonconvergence, and 2
for invalid command-line inputs. The H₂ runner accepts one or more distances;
the helium runner evaluates one exponent triple.

The combined notebook has one shared setup cell. Its H₂ and helium sections
use `H2_SETTINGS` and `HE_SETTINGS`, respectively, so running one section does
not change the other’s SCF settings. Either section can run after shared setup.

### Progress reporting

`build_integrals`, `run_hf`, `run_problem`, and the species calculation
functions accept an optional `progress(message)` callback. They are silent
when it is `None`. The notebook defines its own `print_progress` callback;
the terminal runners use the equivalent function in `handlers.py`. Both print
with immediate flushing. Callers can instead collect messages
in a list or supply another text sink. No reporting state is added to the
physical inputs, integral arrays, SCF settings, or numerical results.

Integral assembly announces the number of unique ERIs and the full array size.
It reports one-electron progress in unique basis pairs, then checks elapsed monotonic time
after each unique ERI. At most about once every five seconds, and at completion,
it reports the number and fraction of unique ERIs evaluated and elapsed seconds.
The percentage measures completed evaluations, not a prediction of remaining time.
Each initial guess is labeled. SCF reports startup tolerances, initial energy,
every iteration's energy, energy/density changes and residual, and the final
convergence or iteration-limit status.

The notebook enables `PROGRESS = print_progress`. Helium optimization shows
an outer-trial summary every ten evaluations and on failure; its inner calls
use `HE_INNER_PROGRESS = None` by default to keep the output manageable.
Setting that to `PROGRESS` enables all inner updates. CLI runners show
progress unless `--quiet` is passed; their final result summaries remain.

### H₂ geometry scan and rotational constant

The notebook defines the shell powers and exponent triples explicitly.
`hydrogen_inputs(R, occupations)` places two unit-charge nuclei at
`(0,0,-R/2)` and `(0,0,R/2)`, loops over atoms, shells, Cartesian powers,
and exponents to create `PrimitiveGaussian` objects, and returns an
`HFProblem`. It uses the same ordering as the standalone runner.

`evaluate(R)` creates `Occupations(1, 1)`, calls `build_integrals` once,
then loops over rotations, calling `make_initial_guess` and `run_hf` for
each. It selects the lowest finite converged result, or raises an error if
none converged. Its scalar cache is keyed by separation, basis, exponent
triples, rotations, `SCFSettings`, and the RHF/UHF choice. It does not
accumulate an ERI array per geometry. A cache miss rebuilds the integrals;
SCF iterations and initial guesses at that geometry reuse them.

The notebook samples a coarse grid and plots total energy, including `1/R`.
It records failed geometries explicitly. If the lowest sampled energy is an
interior point, neighboring distances bound a SciPy `minimize_scalar` search.
The final separation and electronic and total energies are reported. Students
refine the search and SCF tolerances to check stability.

For the triplet comparison, `evaluate_triplet(R)` passes `Occupations(2, 0)`
to `hydrogen_inputs`, builds integrals, and explicitly loops over initial
guesses using `run_hf(..., rhf=False)` with the same basis and SCF settings. A separate scalar cache prevents mixing its results
with the earlier spin sector. The notebook repeats the ten-point grid and
plots both total-energy curves, recording failed triplet calculations.

The rotational-constant cell computes `mu = 1837.15/2`, `I = mu*R_e**2`,
and `B_e = 219474.63/(2*I)` in inverse centimeters explicitly.
This rigid-rotor value approximates the ground-vibrational-state constant
without vibrational averaging.

### Helium exponent optimization

The notebook constructs `he_molecule` with one charge-2 nucleus at the origin
and `he_occupations = Occupations(1, 1)`. Its local
`evaluate_helium(exponents, settings, progress=None, *, rhf=False)` requires
three distinct exponents, constructs the centered s primitives, and calls
`build_integrals`, `make_initial_guess`, and `run_hf` directly. It returns
`(integrals, result)` only for a finite converged result. Primitive validation
rejects nonpositive or nonfinite exponents. This function is reused for the
initial calculation, optimization trials, and final verification.

The notebook’s helium section minimizes over three real log-exponents `theta`, using
`alpha = exp(theta)` to enforce positivity. Each objective evaluation creates
a fresh basis and integrals and converges the inner UHF problem. Invalid or
nearly dependent bases and unconverged SCF attempts receive an infinite
objective value and a failure record. Valid energies come only from
converged inner calculations.

SciPy's Nelder–Mead method runs from three starting triples. The notebook
records each trial's exponents, energy, and status, compares converged outer
results, and reruns the best sorted exponents with tighter SCF tolerances.
It reports the overlap eigenvalue/condition number and plots the running
best energy for each start. The exponent optimization and orbital
optimization are separate levels; a successful outer search alone does not
establish inner convergence or a global optimum.

### Resolving centers and assembling the integral arrays

`build_integrals(molecule, basis, progress=None) -> Integrals` in `integrals.py`:

1. Call `resolve_basis(molecule, basis)` to obtain a tuple of `Gaussian`
   objects with actual coordinates. Atom references are checked here.
2. Allocate `S`, `T`, `V_by_nucleus`, and the full four-index `eri` array.
3. For each unordered basis pair `(mu, nu)` with `mu >= nu`, compute overlap,
   kinetic energy, and attraction to **each** nucleus. Copy each value to the
   transposed entry, including within every `V_by_nucleus` matrix. This uses
   `M(M+1)/2` pairs instead of `M^2`; no parity-based skipping is applied.
4. Enumerate unordered basis pairs `(mu, nu)` with `mu >= nu`, then unordered
   pairs of those pairs. Evaluate each resulting quartet once. Fill all eight
   permutations obtained by swapping within either pair and exchanging the
   pairs. Repeated indices may write the same array entry more than once.
5. Sum the nuclear attraction arrays, form `h = T + V`, and obtain `E_NN`
   from `molecule.nuclear_repulsion`.
6. Mark the arrays read-only and return their `Integrals` container.

For real orbitals, `(mu nu|lam kap)` is unchanged by exchanging either pair's
members or exchanging the two pairs. With `Q = M(M+1)/2` unordered pairs,
only `Q(Q+1)/2` scalar ERIs are evaluated. For the assigned `M=24` basis, this is 45,150
rather than 331,776 evaluations. The full array is retained, so the Fock
sums need no multiplicity factors or indexing changes. No numerical screening
or new approximation is introduced. The order of the basis tuple is preserved.
Occupations are not inputs: the integrals depend only on nuclei and basis.

### Scalar integral algorithms

These functions in `integrals.py` implement HW2's finite sums. Their inputs
are resolved `Gaussian` objects unless otherwise noted.

| Function | Algorithm and output |
| --- | --- |
| `gaussian_product(a, b)` | Complete the square and expand the Cartesian polynomials. Return combined exponent `p`, product center `P`, exponential prefactor, and three coefficient arrays. |
| `product_coefficients(a, b, P_minus_A, P_minus_B)` | Use the one-axis binomial expansion to produce `c[n]` for powers `0` through `a+b`. |
| `gaussian_moment(n, p)` | Return zero for odd `n`; use the gamma-function moment for even `n`. |
| `overlap_raw(a, b)` | Sum polynomial coefficients times Gaussian moments along each axis, multiply the three results and the product prefactor. Return an unnormalized overlap. |
| `overlap(a, b)` | Multiply `overlap_raw` by the two original normalization constants. |
| `kinetic(a, b)` | Apply the HW2 Laplacian expansion to the second Gaussian, producing overlaps with unchanged, raised, and lowered powers. Multiply the entire sum by the original normalization constants. |
| `boys(n, T)` | Return `1/(2*n+1)` at zero argument. Otherwise use HW2's upward or downward recurrence, choosing the direction by argument and requested order. Reject invalid order or argument. |
| `auxiliary_j(n, p, P, C)` | Evaluate the nuclear-attraction auxiliary as finite sums of Boys functions with explicit displacement and exponent factors. |
| `nuclear_attraction(a, b, charge, C)` | Combine the Gaussian product expansion with `auxiliary_j`, normalization, and the factor `-charge`. Return one nucleus's contribution. |
| `relative_coefficient(n, ell, k, p, q)` | Compute the one-axis binomial coefficient in HW2's relative/center-coordinate transformation. |
| `auxiliary_k(n, ell, p, P, q, Q)` | Integrate the center-coordinate Gaussian moments, then reuse `auxiliary_j` for the relative coordinate. |
| `electron_repulsion(a, b, c, d)` | Expand the two Gaussian pairs, sum their coefficients times `auxiliary_k`, and multiply by prefactors and normalizations. Return `(ab | cd)`. |

`multi_indices(upper)` generates componentwise bounded Cartesian index tuples.
`odd_double_factorial(n)` supplies the normalization and moment factors,
including `(-1)!! = 1`. Terms with exactly zero coefficients are skipped.
Kinetic lowering terms are omitted when their coefficients vanish, so negative
powers are never constructed. Shifted overlaps use the original normalization
factors, not the normalization of the temporary raised/lowered Gaussian.

### Evaluating Boys functions by recurrence

`boys(n, T)` uses the relation from HW2 Problem 4:

- At `T == 0`, return the exact limit `1/(2*n+1)`.
- When `T >= n+1`, initialize `F_0` from the error function, then advance
  upward using `F_(k+1) = ((2*k+1)*F_k - exp(-T))/(2*T)` until reaching `n`.
- Otherwise, use `G_k = exp(T)*F_k` and the downward relation
  `G_k = (2*T*G_(k+1) + 1)/(2*k+1)`. This avoids cancellation from subtracting
  nearly equal numbers at small `T`.

For the downward branch, start at order `m = n+16` with `G_m = 0`. Propagate
both the recurrence and an upper bound on the omitted tail down to `n`.
The starting bound is `1/(2*m+1-2*T)`; each step multiplies it by
`2*T/(2*k+1)`. If that bound exceeds `1e-16` times the computed `G_n`, increase
`m` by 16 and repeat. Finally multiply by `exp(-T)`. The bound controls
truncation error; ordinary floating-point roundoff still applies.

The scalar interface is unchanged and the solver performs no Boys quadrature.
Tests compare results to an independent special-function expression, including
tiny arguments, large arguments, higher orders, and both sides of the switch.

### Solving an orbital eigenproblem

Two functions in `scf.py` handle the nonorthogonal spatial basis:

- `orthogonalizer(S)` diagonalizes `S = U s U.T`, then returns
  `X = U s^(-1/2) U.T`. Reject the basis if its smallest overlap eigenvalue is
  at most `1e-10` times its largest, or the largest is nonpositive.
- `solve_orbitals(F, X)` diagonalizes `X.T @ F @ X`. Return the ascending
  orbital energies and the coefficients transformed back by `X`.

The resulting coefficients satisfy `C.T @ S @ C = I` to numerical precision.
The code keeps the full independent basis; it does not discard small-overlap
modes to repair a dependent basis.

`make_initial_guess(integrals, occupations, rotation=0.0, *, rhf=False)` first solves the
one-body problem using `h` and copies those orbitals into both spin sectors.
For a nonzero rotation, it mixes the last occupied and first unoccupied
orbital by opposite angles in the two spin sectors. Empty or fully occupied
sectors have no such pair and are left unchanged. The rotation preserves
orthonormality and electron counts. With `rhf=True`, it requires paired
occupations and rotates both spin sectors by the same angle.

### Constructing densities, Fock matrices, and energy

| Function in `scf.py` | Inputs → output and role |
| --- | --- |
| `occupation_numbers(occupations, M)` | An `Occupations` object → a `(2,M)` zero/one array using `indices` for each spin. |
| `density_matrices(C, occupations)` | Coefficients and occupation rule → `(2,M,M)` densities, each `(C * n) @ C.T`. |
| `fock_matrices(integrals, P, *, rhf=False)` | Fixed integrals and two densities → `(2,M,M)` Fock matrices using the explicit Coulomb and exchange sums. |
| `total_energy(integrals, P, F)` | A density and its matching Fock matrices → `E_NN + 0.5 * sum(P * (h + F))`. |
| `residuals(S, P, F)` | Return `F @ P @ S - S @ P @ F` separately for each spin. |
| `spin_squared(C, S, occupations)` | Compare occupied up/down spatial orbitals through their overlaps and return the determinant's spin-squared expectation. |

For every `mu,nu` entry, `fock_matrices` starts from `h[mu,nu]` and adds
`(P_up + P_down)[lam,kap] * eri[mu,nu,lam,kap]` summed over `lam,kap`.
It subtracts `P_spin[lam,kap] * eri[mu,lam,nu,kap]` for that spin. This is
where the spin distinction enters: Coulomb uses both populations, exchange
uses the same spin only.

The electron count is `trace(P_spin @ S)`. Nuclear repulsion is added once by
`total_energy`, and is not inserted into the one-electron Fock matrix.

### Closed-shell RHF mode

`rhf=False` is the default on the solver and runners. Pass `rhf=True` to
`run_hf`, `run_problem`, `calculate_hydrogen`, `calculate_helium`, or
`helium_energy`; the command-line runners accept `--rhf`. The notebook exposes
`RHF = False` in shared setup, includes the mode in the hydrogen energy cache
key, and always uses UHF for the triplet scan.

`validate_rhf_occupations(occupations, M)` requires identical sets of occupied
orbital indices in the two spin sectors. `run_problem` checks this before
building integrals. Supplied initial coefficients must be identical between
spins within absolute tolerance `1e-12`; after validation, the solver copies
one spin block to the other. Spin-asymmetric guesses raise `ValueError`.

Both spin densities remain identical throughout the iteration, including
damping. `fock_matrices(..., rhf=True)` checks this equality and builds only
one Fock matrix, using `P_total = 2*P_up` and exchange density `P_total/2`.
It copies that matrix to both spin slots, and `run_hf` performs one orbital
diagonalization per iteration. The result retains the usual two-spin shapes,
so energy, electron-count, and plotting code can be reused. Closed-shell RHF
has zero spin-squared expectation up to roundoff. Open-shell occupations,
including triplet H₂, require the default UHF mode; ROHF is not implemented.

### SCF iteration and convergence

`run_hf(integrals, occupations, settings=None, initial_coefficients=None, progress=None, *, rhf=False)`
returns an `SCFResult`.

**Initialization:** choose default settings when omitted, compute `X` with
`orthogonalizer`, and call `initialize_coefficients` to validate occupations
and create a core-Hamiltonian guess or copy the supplied coefficients. A supplied guess must be finite, have shape `(2,M,M)`, and
satisfy `C.T @ S @ C = I` within absolute tolerance `1e-9` for each spin.
Compute the initial orbital densities, matching Fock matrices, and energy.
Initialize `P_input` to those densities and `history` to an empty list.

`run_hf` orchestrates the steps below. Each mathematical step is a separate
function in `scf.py`, so it can be read and completed independently.

| Step | Function | Result |
| --- | --- | --- |
| Prepare the nonorthogonal basis | `orthogonalizer(S)` | Transformation `X`. |
| Prepare initial orbitals | `initialize_coefficients(integrals, occupations, initial_coefficients=None, *, rhf=False)` | A new, validated coefficient array; calls `make_initial_guess` when no guess is supplied. |
| Build the densities | `density_matrices(C, occupations)` | Orbital densities for the two spin sectors. |
| Build the Fock matrices | `fock_matrices(integrals, P, *, rhf=False)` | Coulomb and exchange contributions added to `h`. |
| Update the orbitals | `update_orbitals(F, X, *, rhf=False)` | New coefficients from `solve_orbitals`; one diagonalization for RHF, two for UHF. |
| Evaluate total energy | `total_energy(integrals, P, F)` | Energy including nuclear repulsion once. |
| Measure changes | `iteration_diagnostics(iteration, S, P, F, energy, previous_density, previous_energy)` | An `SCFIteration` containing energy change, density change, and residual. |
| Decide convergence | `has_converged(step, settings)` | True only when all three tolerances pass. |
| Mix the next input | `mix_densities(P, P_input, damping)` | `(1-damping)*P + damping*P_input`, without modifying either input. |
| Evaluate orbital energies | `orbital_energy_expectations(C, F)` | Fock expectations, equal to eigenvalues at convergence. |
| Assemble the result | `build_scf_result(integrals, occupations, C, P, F, energy, history, converged)` | `SCFResult` with energies, arrays, occupations, spin, and history. |

**Each update:**

1. Call `fock_matrices` on `P_input`, then `update_orbitals`.
2. Call `density_matrices` on the new coefficients, rebuild their Fock
   matrices, and call `total_energy` using that same orbital density.
3. Call `iteration_diagnostics` against the previous orbital density and
   energy; append the returned record to the history.
4. Accept the new orbital state. Stop if `has_converged` returns true.
5. Otherwise call `mix_densities` to prepare the next iteration's input.

The distinction between `P` and `P_input` is intentional. `P` comes from
occupied orbitals and is the state being reported. `P_input` may be a mixture
used only to generate the next update. Mixing never changes which density is
used with the reported energy.

**Return:** `build_scf_result` packages the final orbital state, occupation
array, orbital-energy expectations, spin diagnostic, and history. Reaching the limit returns
`converged=False` and an explanatory message. Invalid inputs raise `ValueError`;
failure to converge is an ordinary result the caller must check.

### Cost and implementation scope

At fixed angular degree, storing and assembling the full ERI array scales
as `O(M^4)`; attraction also requires `O(n_nuclei * M^2)` work and storage
for its per-nucleus contributions. Each SCF update uses `O(M^4)` Fock sums
and `O(M^3)` dense diagonalizations. Scalar integral cost also increases
with angular degree. Permutation reuse reduces scalar ERI evaluations by
nearly a factor of eight at large `M`; it does not change the asymptotic
scaling, full-array memory, or Fock-build cost. History uses one small record
per update.

The implementation favors direct correspondence to HW2. NumPy handles dense
arrays and eigensystems; Python's `math` module supplies the error function
that seeds the Boys recurrence. The surrounding sums remain explicit Python
loops. SciPy supplies the notebook’s outer geometry/exponent optimizers and
independent reference values in the tests; it is not needed by the core SCF
or integral routines.

## 3. Persistence and lifetime of data

This program currently performs a complete calculation in one process.
Its computational state is kept in memory; it has no checkpoint or restart format.

| Data | Lifetime and reuse |
| --- | --- |
| `HFProblem` and `SCFSettings` | Supplied by the caller; can be reused to start calculations. Geometry records are immutable, so a new geometry uses a new `Molecule`. |
| Resolved `Gaussian` tuple | Local to integral assembly. Resolve again after changing the geometry. |
| `Integrals` | Kept by the caller and reused across SCF steps or different guesses/occupations for unchanged nuclei and basis. |
| Intermediate `C`, `P`, `F`, `P_input` | Local to one SCF call; replaced during iteration. |
| `SCFResult` | Kept by the caller after the run. Its coefficients can be supplied as a later guess if they satisfy the new call's shape and overlap requirements. |
| Notebook energy records and optimization histories | Kept in the running kernel; H₂ caches scalars rather than ERI arrays. Saving a notebook preserves displayed outputs, not live Python objects. |
| Printed runner output | Sent to the terminal. No result file is automatically written. |

Changing charges, nuclear positions, basis centers, powers, exponents, or
basis order requires new integral data. A geometry scan therefore constructs
a new molecule, resolves centers, rebuilds the integrals, and runs SCF for
each separation. Changing only spin populations, occupation selection, or
the initial guess can reuse the existing `Integrals` object.

The Markdown and generated HTML are documentation artifacts, independent of
the solver state. Rebuild the browser document with
`bash scripts/build_hf_v1_design_html.sh` from the repository root after edits.

## 4. Entry points and verification

From `Problem Set 3`, in the existing NumPy/SciPy environment:

```bash
python molecular_hydrogen_hf_v1.py
python helium_hf_v1.py --exponents 0.30 1.20 4.80
jupyter lab hf_v1.ipynb
python molecular_hydrogen_hf_v1.py --basis s --exponents 0.30
python -m unittest discover -s tests -v
```

The tests in [tests/test_hf_v1_integrals.py](tests/test_hf_v1_integrals.py) compare scalar
integrals with closed forms, center derivatives, symmetry identities, and
translation invariance. They also compare every entry of the symmetry-filled
tensor against direct evaluation for an off-center mixed s/p/d basis, count
unique evaluations, and compare resulting Fock matrices and energies.
One-electron tests compare the mirrored overlap, kinetic, and per-nucleus
attraction matrices against full evaluation in an off-center mixed s/p/d
basis, and verify the reduced number of scalar calls. [tests/test_hf_v1_scf.py](tests/test_hf_v1_scf.py) checks electron
counts, orbital orthonormality, density/energy consistency, Slater–Condon
agreement, convergence behavior, invalid inputs, and the example basis
construction. The three-exponent `s`, `sp`, and `spd` configurations have
6, 24, and 60 spatial functions, respectively; tests check their overlap
matrices without running a full 60-function ERI calculation.

[Handler tests](tests/test_hf_v1_handlers.py) check species setup, reuse of
integrals across guesses, exclusion of failed results, and rotational units.
