"""Starter code for the Gaussian-basis hydrogen homework.

The full spatial basis functions are unnormalized s-type primitives

    g_i(r) = exp(-alpha_i * r**2),

with the constant angular factor Y_00 absorbed into the linear coefficients.
For fixed positive exponents, the best coefficients are found from

    H c = E S c.

Student tasks are marked TODO. Use hydrogen_gto_exploration.ipynb as the
interactive workspace for running calculations and making figures. Do not
replace the generalized eigenvalue problem with an ordinary eigenvalue problem
unless you first orthogonalize this nonorthogonal basis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import LinAlgError, eigh
from scipy.optimize import minimize

FloatArray = NDArray[np.float64]
EXACT_HYDROGEN_ENERGY = -0.5  # hartree


@dataclass(frozen=True)
class BasisResult:
    """Store the optimized basis data reported in Problem 7c.

    Attributes
    ----------
    n_primitives : int
        Number of primitive Gaussian functions in the basis.
    exponents : FloatArray
        Sorted optimized Gaussian exponents.
    coefficients : FloatArray
        Coefficients of the lowest generalized eigenstate.
    energy : float
        Variational ground-state energy in hartree.
    """

    n_primitives: int
    exponents: FloatArray
    coefficients: FloatArray
    energy: float


def _validate_exponent(alpha: float) -> None:
    """Validate the positive-exponent requirement used in Problem 7b.

    Parameters
    ----------
    alpha : float
        Gaussian exponent to validate.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``alpha`` is nonfinite or not strictly positive.
    """
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"Gaussian exponents must be positive and finite; got {alpha!r}.")


def overlap_element(alpha_i: float, alpha_j: float) -> float:
    """Evaluate the overlap matrix element derived in Problem 6a.

    Parameters
    ----------
    alpha_i : float
        Exponent of the first unnormalized s-type primitive.
    alpha_j : float
        Exponent of the second unnormalized s-type primitive.

    Returns
    -------
    float
        The scalar overlap matrix element ``S_ij``.

    Raises
    ------
    ValueError
        If either exponent is nonfinite or not strictly positive.
    """
    _validate_exponent(alpha_i)
    _validate_exponent(alpha_j)
    raise NotImplementedError("Implement the overlap integral from your derivation.")


def kinetic_element(alpha_i: float, alpha_j: float) -> float:
    """Evaluate the kinetic-energy matrix element derived in Problem 6b.

    Parameters
    ----------
    alpha_i : float
        Exponent of the first unnormalized s-type primitive.
    alpha_j : float
        Exponent of the second unnormalized s-type primitive.

    Returns
    -------
    float
        The scalar kinetic-energy matrix element ``T_ij``.

    Raises
    ------
    ValueError
        If either exponent is nonfinite or not strictly positive.
    """
    _validate_exponent(alpha_i)
    _validate_exponent(alpha_j)
    raise NotImplementedError("Implement the kinetic-energy integral.")


def nuclear_attraction_element(
    alpha_i: float,
    alpha_j: float,
    nuclear_charge: float = 1.0,
) -> float:
    """Evaluate the electron-nucleus attraction element from Problem 6c.

    Parameters
    ----------
    alpha_i : float
        Exponent of the first unnormalized s-type primitive.
    alpha_j : float
        Exponent of the second unnormalized s-type primitive.
    nuclear_charge : float, optional
        Positive nuclear charge ``Z`` in the operator defined in Problem 6c.

    Returns
    -------
    float
        The scalar electron-nucleus attraction matrix element ``V_ij``.

    Raises
    ------
    ValueError
        If an exponent or the nuclear charge is nonfinite or not positive.
    """
    _validate_exponent(alpha_i)
    _validate_exponent(alpha_j)
    if not np.isfinite(nuclear_charge) or nuclear_charge <= 0.0:
        raise ValueError("nuclear_charge must be positive and finite.")
    raise NotImplementedError("Implement the electron-nucleus attraction integral.")


def build_matrices(
    exponents: Iterable[float],
    nuclear_charge: float = 1.0,
) -> tuple[FloatArray, FloatArray]:
    """Construct the matrices defined in Problems 5 and 6d.

    Parameters
    ----------
    exponents : Iterable[float]
        Positive Gaussian exponents defining the trial basis.
    nuclear_charge : float, optional
        Positive nuclear charge used in the one-electron Hamiltonian.

    Returns
    -------
    hamiltonian : FloatArray
        Symmetric Hamiltonian matrix ``H``.
    overlap : FloatArray
        Symmetric overlap matrix ``S``.

    Raises
    ------
    ValueError
        If the exponent sequence is empty, nonfinite, or nonpositive.
    """
    alpha = np.asarray(list(exponents), dtype=float)
    if alpha.ndim != 1 or alpha.size == 0:
        raise ValueError("exponents must be a nonempty one-dimensional sequence.")
    if np.any(~np.isfinite(alpha)) or np.any(alpha <= 0.0):
        raise ValueError("All Gaussian exponents must be positive and finite.")

    n = alpha.size
    hamiltonian = np.empty((n, n), dtype=float)
    overlap = np.empty((n, n), dtype=float)

    # TODO: populate hamiltonian and overlap.
    raise NotImplementedError("Assemble H and S from the matrix-element functions.")


def solve_lowest_state(
    exponents: Iterable[float],
    nuclear_charge: float = 1.0,
) -> tuple[float, FloatArray, FloatArray]:
    """Obtain the lowest variational state described in Problem 5b.

    Parameters
    ----------
    exponents : Iterable[float]
        Positive Gaussian exponents defining the trial basis.
    nuclear_charge : float, optional
        Positive nuclear charge used in the one-electron Hamiltonian.

    Returns
    -------
    energy : float
        Lowest generalized eigenvalue in hartree.
    coefficients : FloatArray
        Corresponding coefficient vector, normalized in the overlap metric.
    overlap : FloatArray
        Overlap matrix used for normalization and later stability diagnostics.
    """
    raise NotImplementedError("Solve the symmetric generalized eigenvalue problem.")


def ordered_exponents_from_log_parameters(log_exponents: FloatArray) -> FloatArray:
    """Convert the log-space variables used in Problem 7b to ordered exponents.

    Parameters
    ----------
    log_exponents : FloatArray
        One-dimensional array of logarithmic exponent parameters.

    Returns
    -------
    FloatArray
        Sorted, strictly positive Gaussian exponents.

    Raises
    ------
    ValueError
        If the input is empty or not one-dimensional.
    """
    values = np.asarray(log_exponents, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("log_exponents must be a nonempty one-dimensional array.")
    return np.sort(np.exp(values))


def energy_objective(
    log_exponents: FloatArray,
    nuclear_charge: float = 1.0,
) -> float:
    """Evaluate the nested variational objective discussed in Problem 5c.

    Parameters
    ----------
    log_exponents : FloatArray
        Logarithmic Gaussian exponents varied in Problem 7b.
    nuclear_charge : float, optional
        Positive nuclear charge used in the one-electron Hamiltonian.

    Returns
    -------
    float
        Lowest variational energy, or a finite penalty for an invalid trial.
    """
    exponents = ordered_exponents_from_log_parameters(log_exponents)
    try:
        energy, _, _ = solve_lowest_state(exponents, nuclear_charge=nuclear_charge)
    except (ValueError, LinAlgError, FloatingPointError):
        return 1.0e6
    if not np.isfinite(energy):
        return 1.0e6
    return float(energy)


def initial_log_exponents(n_primitives: int) -> FloatArray:
    """Generate a starting point for the multistart search in Problem 7b.

    Parameters
    ----------
    n_primitives : int
        Number of primitive Gaussian functions in the trial basis.

    Returns
    -------
    FloatArray
        Initial logarithmic exponent parameters.

    Raises
    ------
    ValueError
        If ``n_primitives`` is less than one.
    """
    if n_primitives < 1:
        raise ValueError("n_primitives must be at least one.")
    if n_primitives == 1:
        return np.log(np.array([0.30]))
    return np.log(np.geomspace(0.10, 12.0, n_primitives))


def optimize_exponents(
    n_primitives: int,
    *,
    nuclear_charge: float = 1.0,
    n_starts: int = 6,
    random_seed: int = 2026,
) -> BasisResult:
    """Optimize the nonlinear exponent parameters required in Problem 7b.

    Parameters
    ----------
    n_primitives : int
        Number of primitive Gaussian functions in the trial basis.
    nuclear_charge : float, optional
        Positive nuclear charge used in the one-electron Hamiltonian.
    n_starts : int, optional
        Number of local-search starting points.
    random_seed : int, optional
        Seed used to generate reproducible perturbed starting points.

    Returns
    -------
    BasisResult
        Optimized exponents, coefficients, and variational energy.

    Raises
    ------
    ValueError
        If ``n_primitives`` or ``n_starts`` is less than one.
    RuntimeError
        If no search produces a finite variational energy.
    """
    if n_primitives < 1:
        raise ValueError("n_primitives must be at least one.")
    if n_starts < 1:
        raise ValueError("n_starts must be at least one.")

    rng = np.random.default_rng(random_seed + n_primitives)
    base = initial_log_exponents(n_primitives)
    starts = [base]
    for _ in range(n_starts - 1):
        starts.append(base + rng.normal(loc=0.0, scale=0.65, size=n_primitives))

    # These log-space bounds correspond to approximately 3.4e-4 <= alpha <= 3.0e3.
    bounds = [(-8.0, 8.0)] * n_primitives
    best = None

    for start in starts:
        result = minimize(
            energy_objective,
            x0=start,
            args=(nuclear_charge,),
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": 2000,
                "ftol": 1.0e-13,
                "gtol": 1.0e-8,
                "maxls": 50,
            },
        )
        if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
            best = result

    if best is None:
        raise RuntimeError("No exponent optimization produced a finite energy.")

    exponents = ordered_exponents_from_log_parameters(best.x)
    energy, coefficients, overlap = solve_lowest_state(
        exponents,
        nuclear_charge=nuclear_charge,
    )

    return BasisResult(
        n_primitives=n_primitives,
        exponents=exponents,
        coefficients=coefficients,
        energy=float(energy),
    )


def evaluate_gaussian_expansion(
    radius: FloatArray,
    exponents: FloatArray,
    coefficients: FloatArray,
) -> FloatArray:
    """Evaluate the trial wavefunction used in Problem 7d(iii)-(iv).

    Parameters
    ----------
    radius : FloatArray
        Radial coordinates at which to evaluate the trial function.
    exponents : FloatArray
        Gaussian exponents in the optimized basis.
    coefficients : FloatArray
        Linear coefficients associated with the exponents.

    Returns
    -------
    FloatArray
        Trial-wavefunction values with the same shape as ``radius``.
    """
    raise NotImplementedError("Evaluate the optimized Gaussian expansion.")


def overlap_condition_number(overlap: FloatArray) -> float:
    """Evaluate the overlap-matrix conditioning diagnostic from Problem 8.

    Parameters
    ----------
    overlap : FloatArray
        Square overlap matrix for the Gaussian basis under study.

    Returns
    -------
    float
        Matrix 2-norm condition number defined and interpreted in Problem 8.

    Raises
    ------
    ValueError
        If ``overlap`` is not a finite square matrix.
    """
    matrix = np.asarray(overlap, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("overlap must be a square matrix.")
    if np.any(~np.isfinite(matrix)):
        raise ValueError("overlap must contain only finite values.")
    raise NotImplementedError("Use the numerical-stability definition in Problem 8.")


def smallest_overlap_eigenvalue(overlap: FloatArray) -> float:
    """Return the smallest overlap eigenvalue requested in Problem 8a.

    Parameters
    ----------
    overlap : FloatArray
        Real symmetric overlap matrix for the Gaussian basis.

    Returns
    -------
    float
        Smallest eigenvalue of the overlap matrix.

    Raises
    ------
    ValueError
        If ``overlap`` is not a finite square matrix.
    """
    matrix = np.asarray(overlap, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("overlap must be a square matrix.")
    if np.any(~np.isfinite(matrix)):
        raise ValueError("overlap must contain only finite values.")
    raise NotImplementedError("Use the overlap-spectrum diagnostic from Problem 8a.")


def exact_hydrogen_1s(radius: FloatArray, nuclear_charge: float = 1.0) -> FloatArray:
    """Evaluate the normalized reference orbital used in Problem 7d(iii).

    Parameters
    ----------
    radius : FloatArray
        Radial coordinates in bohr.
    nuclear_charge : float, optional
        Nuclear charge of the hydrogenic ion.

    Returns
    -------
    FloatArray
        Exact hydrogenic 1s orbital values at ``radius``.
    """
    r = np.asarray(radius, dtype=float)
    z = float(nuclear_charge)
    return (z**3 / np.pi) ** 0.5 * np.exp(-z * r)


def radial_probability(radius: FloatArray, wavefunction: FloatArray) -> FloatArray:
    """Evaluate the radial distribution requested in Problem 7d(iv).

    Parameters
    ----------
    radius : FloatArray
        Radial coordinates in bohr.
    wavefunction : FloatArray
        Spherically symmetric orbital values at ``radius``.

    Returns
    -------
    FloatArray
        Radial probability density values at ``radius``.
    """
    r = np.asarray(radius, dtype=float)
    psi = np.asarray(wavefunction, dtype=float)
    return 4.0 * np.pi * r**2 * np.abs(psi) ** 2


def print_results(results: list[BasisResult]) -> None:
    """Print the optimized-basis summary requested in Problem 7c.

    Parameters
    ----------
    results : list[BasisResult]
        Optimized results ordered by basis size.

    Returns
    -------
    None
    """
    header = (
        f"{'N':>2}  {'Energy / Eh':>16}  {'Error / Eh':>13}  Exponents"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        error = result.energy - EXACT_HYDROGEN_ENERGY
        exponent_text = ", ".join(f"{value:.8g}" for value in result.exponents)
        print(
            f"{result.n_primitives:2d}  {result.energy:16.10f}  "
            f"{error:13.5e}  {exponent_text}"
        )


def plot_energy_convergence(results: list[BasisResult]) -> None:
    """Create the energy-convergence figure required by Problem 7d(i).

    Parameters
    ----------
    results : list[BasisResult]
        Optimized results ordered by basis size.

    Returns
    -------
    None
    """
    n_values = np.array([result.n_primitives for result in results])
    energies = np.array([result.energy for result in results])

    fig = plt.figure(figsize=(7.0, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(n_values, energies, marker="o", label="optimized Gaussian basis")
    ax.axhline(EXACT_HYDROGEN_ENERGY, linestyle="--", label="exact hydrogen")
    ax.set_xlabel("Number of Gaussian primitives")
    ax.set_ylabel("Ground-state energy / hartree")
    ax.set_title("Variational convergence of the hydrogen ground-state energy")
    ax.legend()
    fig.tight_layout()
    fig.savefig("hydrogen_energy_convergence.pdf")
    plt.show()


def plot_energy_error(results: list[BasisResult]) -> None:
    """Create the logarithmic error figure required by Problem 7d(ii).

    Parameters
    ----------
    results : list[BasisResult]
        Optimized results ordered by basis size.

    Returns
    -------
    None
    """
    n_values = np.array([result.n_primitives for result in results])
    errors = np.array([result.energy - EXACT_HYDROGEN_ENERGY for result in results])

    fig = plt.figure(figsize=(7.0, 4.8))
    ax = fig.add_subplot(111)
    ax.semilogy(n_values, errors, marker="o")
    ax.set_xlabel("Number of Gaussian primitives")
    ax.set_ylabel(r"$E_N-E_{\mathrm{exact}}$ / hartree")
    ax.set_title("Hydrogen basis-set error")
    fig.tight_layout()
    fig.savefig("hydrogen_energy_error.pdf")
    plt.show()


def plot_wavefunctions(results: list[BasisResult], radius_max: float = 6.0) -> None:
    """Create the orbital-comparison figure required by Problem 7d(iii).

    Parameters
    ----------
    results : list[BasisResult]
        Optimized results ordered by basis size.
    radius_max : float, optional
        Largest radial coordinate shown, in bohr.

    Returns
    -------
    None
    """
    radius = np.linspace(0.0, radius_max, 800)

    fig = plt.figure(figsize=(7.0, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(radius, exact_hydrogen_1s(radius), linewidth=2.0, label="exact 1s")
    for result in results:
        psi = evaluate_gaussian_expansion(
            radius,
            result.exponents,
            result.coefficients,
        )
        ax.plot(radius, psi, label=f"N={result.n_primitives}")
    ax.set_xlabel(r"$r$ / bohr")
    ax.set_ylabel(r"$\psi(r)$")
    ax.set_title("Hydrogen 1s orbital and Gaussian approximations")
    ax.legend()
    fig.tight_layout()
    fig.savefig("hydrogen_wavefunctions.pdf")
    plt.show()


def plot_radial_probabilities(results: list[BasisResult], radius_max: float = 8.0) -> None:
    """Create the radial-probability figure required by Problem 7d(iv).

    Parameters
    ----------
    results : list[BasisResult]
        Optimized results ordered by basis size.
    radius_max : float, optional
        Largest radial coordinate shown, in bohr.

    Returns
    -------
    None
    """
    radius = np.linspace(0.0, radius_max, 1000)
    exact_probability = radial_probability(radius, exact_hydrogen_1s(radius))

    fig = plt.figure(figsize=(7.0, 4.8))
    ax = fig.add_subplot(111)
    ax.plot(radius, exact_probability, linewidth=2.0, label="exact 1s")
    for result in results:
        psi = evaluate_gaussian_expansion(
            radius,
            result.exponents,
            result.coefficients,
        )
        ax.plot(
            radius,
            radial_probability(radius, psi),
            label=f"N={result.n_primitives}",
        )
    ax.set_xlabel(r"$r$ / bohr")
    ax.set_ylabel(r"$4\pi r^2|\psi(r)|^2$")
    ax.set_title("Hydrogen radial probability distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig("hydrogen_radial_probability.pdf")
    plt.show()


def spin_orbit_matrix_p(zeta: float = 1.0) -> FloatArray:
    """Construct the p-shell spin-orbit matrix assigned in Problem 9b-c.

    Parameters
    ----------
    zeta : float, optional
        Scalar spin-orbit coupling factor multiplying the angular operator.

    Returns
    -------
    FloatArray
        Real symmetric 6-by-6 matrix in the uncoupled basis specified in
        Problem 9.

    Raises
    ------
    ValueError
        If ``zeta`` is not finite.
    """
    if not np.isfinite(zeta):
        raise ValueError("zeta must be finite.")
    raise NotImplementedError("Construct the angular matrix from Problem 9b.")


def solve_spin_orbit_p(zeta: float = 1.0) -> tuple[FloatArray, FloatArray]:
    """Diagonalize the p-shell spin-orbit model used in Problem 9c.

    Parameters
    ----------
    zeta : float, optional
        Scalar spin-orbit coupling factor used in Problem 9.

    Returns
    -------
    eigenvalues : FloatArray
        Spin-orbit eigenvalues in ascending order.
    eigenvectors : FloatArray
        Corresponding orthonormal eigenvectors stored by column.
    """
    matrix = spin_orbit_matrix_p(zeta=zeta)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return eigenvalues, eigenvectors


def run_single_gaussian_check() -> None:
    """Run the analytic one-primitive validation specified in Problem 7a.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the computed energy or overlap normalization fails the check.
    """
    alpha_exact_for_one_gaussian = 8.0 / (9.0 * np.pi)
    energy_exact_for_one_gaussian = -4.0 / (3.0 * np.pi)
    energy, coefficients, overlap = solve_lowest_state([alpha_exact_for_one_gaussian])

    assert np.isclose(energy, energy_exact_for_one_gaussian, atol=1.0e-10)
    assert np.isclose(coefficients.T @ overlap @ coefficients, 1.0, atol=1.0e-10)
    print("One-Gaussian analytic check passed.")
