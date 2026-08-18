"""Starter code for the Gaussian-basis hydrogen homework.

Author: Jack Mango
Affiliation: Graduate Student, Harvard University
Email: mailto:jackmango@g.harvard.edu
GitHub: https://github.com/jack-mango
Updated: August 18, 2026

The full spatial basis functions are unnormalized s-type primitives

    g_i(r) = exp(-alpha_i * r**2),

with the constant angular factor Y_00 absorbed into the linear coefficients.
For fixed positive exponents, the best coefficients are found from

    H c = E S c.

Student tasks are marked TODO. Use hydrogen_gto_exploration.ipynb as the
interactive workspace for running calculations and making figures. Do not
replace the generalized eigenvalue problem with an ordinary eigenvalue problem
unless you first orthogonalize this nonorthogonal basis.

Problem 7 asks you to extend this machinery to fixed-angular-momentum
primitives of the form

    chi_i(r, Omega) = N_i * r**l * exp(-alpha_i * r**2) * Y_lm(Omega).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import LinAlgError, eigh
from scipy.optimize import minimize
from scipy.special import gamma

FloatArray = NDArray[np.float64]
EXACT_HYDROGEN_ENERGY = -0.5  # hartree
EXACT_HYDROGEN_2S_ENERGY = -0.125  # hartree
EXACT_HYDROGEN_2P_ENERGY = -0.125  # hartree


@dataclass(frozen=True)
class BasisResult:
    """Store optimized basis data used in Problems 6 and 7.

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

def overlap_element(alpha_i: float, alpha_j: float) -> float:
    """Evaluate the overlap matrix element derived in Problem 5a.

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

    """
    # TODO: implement the closed-form overlap integral from Problem 5a.
    raise NotImplementedError("Implement the overlap integral from your derivation.")


def kinetic_element(alpha_i: float, alpha_j: float) -> float:
    """Evaluate the kinetic-energy matrix element derived in Problem 5b.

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

    """
    # TODO: implement the closed-form kinetic-energy integral from Problem 5b.
    raise NotImplementedError("Implement the kinetic-energy integral.")


def nuclear_attraction_element(
    alpha_i: float,
    alpha_j: float,
    nuclear_charge: float = 1.0,
) -> float:
    """Evaluate the electron-nucleus attraction element from Problem 5c.

    Parameters
    ----------
    alpha_i : float
        Exponent of the first unnormalized s-type primitive.
    alpha_j : float
        Exponent of the second unnormalized s-type primitive.
    nuclear_charge : float, optional
        Positive nuclear charge ``Z`` in the operator defined in Problem 5c.

    Returns
    -------
    float
        The scalar electron-nucleus attraction matrix element ``V_ij``.

    Raises
    ------
    ValueError
        If an exponent or the nuclear charge is nonfinite or not positive.
    """
    # TODO: implement the closed-form electron-nucleus attraction integral
    # from Problem 5c using the operator -Z / r.
    raise NotImplementedError("Implement the electron-nucleus attraction integral.")


def build_matrices(
    exponents: Iterable[float],
    nuclear_charge: float = 1.0,
) -> tuple[FloatArray, FloatArray]:
    """Construct the matrices used in the variational reminder and Problem 5d.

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

    # TODO: populate H and S from the scalar matrix-element functions.
    raise NotImplementedError("Assemble H and S from the matrix-element functions.")


def solve_lowest_state(
    exponents: Iterable[float],
    nuclear_charge: float = 1.0,
) -> tuple[float, FloatArray, FloatArray]:
    """Obtain the lowest variational state described in the variational reminder.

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
    # TODO: solve the generalized eigenvalue problem H c = E S c and return
    # the lowest eigenvalue, its eigenvector, and the overlap matrix.
    raise NotImplementedError("Solve the symmetric generalized eigenvalue problem.")


def ordered_exponents_from_log_parameters(log_exponents: FloatArray) -> FloatArray:
    """Convert the log-space variables used in Problem 6b to ordered exponents.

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
    """Evaluate the nested variational objective discussed in the variational reminder.

    Parameters
    ----------
    log_exponents : FloatArray
        Logarithmic Gaussian exponents varied in Problem 6b.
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
    """Generate a starting point for the multistart search in Problem 6b.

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
    """Optimize the nonlinear exponent parameters required in Problem 6b.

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
    """Evaluate the trial wavefunction used in Problem 6d(iii)-(iv).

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
    wavefunction = np.sum(coefficients[np.newaxis, :] * np.exp(-exponents[np.newaxis, :] * radius[:, np.newaxis] ** 2), axis=1)
    return wavefunction

def overlap_condition_number(overlap: FloatArray) -> float:
    """Evaluate the overlap-matrix conditioning diagnostic from Problem 6.

    Parameters
    ----------
    overlap : FloatArray
        Square overlap matrix for the Gaussian basis under study.

    Returns
    -------
    float
        Matrix 2-norm condition number defined and interpreted in Problem 6.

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
    eig_v, eig_vec = eigh(matrix)
    cond_number = np.max(np.abs(eig_v)) / np.min(np.abs(eig_v))
    return cond_number


def smallest_overlap_eigenvalue(overlap: FloatArray) -> float:
    """Return the smallest overlap eigenvalue requested in Problems 6c and 6e.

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
    eig_v, eig_vec = eigh(matrix)
    return np.min(np.abs(eig_v))


def exact_hydrogen_1s(radius: FloatArray, nuclear_charge: float = 1.0) -> FloatArray:
    """Evaluate the normalized reference orbital used in Problem 6d(iii)-(iv).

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
    """Evaluate the radial distribution requested in Problem 6d(iv).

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


def print_results(
    results: list[BasisResult],
    nuclear_charge: float = 1.0,
) -> None:
    """Print the optimized-basis summary requested in Problem 6c.

    Parameters
    ----------
    results : list[BasisResult]
        Optimized results ordered by basis size.
    nuclear_charge : float, optional
        Positive nuclear charge used when rebuilding overlap matrices.

    Returns
    -------
    None
    """
    header = (
        f"{'N':>2}  {'Energy / Eh':>16}  {'Error / Eh':>13}  "
        f"{'lambda_min(S)':>15}  {'cond(S)':>13}  Basis data"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        error = result.energy - EXACT_HYDROGEN_ENERGY
        _, overlap = build_matrices(result.exponents, nuclear_charge=nuclear_charge)
        lambda_min = smallest_overlap_eigenvalue(overlap)
        cond_number = overlap_condition_number(overlap)
        exponent_text = ", ".join(f"{value:.8g}" for value in result.exponents)
        coefficient_text = ", ".join(f"{value:.8g}" for value in result.coefficients)
        print(
            f"{result.n_primitives:2d}  {result.energy:16.10f}  "
            f"{error:13.5e}  {lambda_min:15.6e}  {cond_number:13.6e}  "
            f"a = {exponent_text}"
        )
        print(
            f"{'':2}  {'':16}  {'':13}  {'':15}  {'':13}  "
            f"c = {coefficient_text}"
        )


def normalization_constant_fixed_l(alpha: float, angular_momentum: int) -> float:
    """TODO for Problem 7d: normalize a fixed-``l`` primitive.

    Parameters
    ----------
    alpha : float
        Positive Gaussian exponent in ``r**l * exp(-alpha * r**2)``.
    angular_momentum : int
        Nonnegative angular momentum quantum number ``l``.

    Returns
    -------
    float
        The normalization constant ``N_i`` from Problem 7d.

    Raises
    ------
    ValueError
        If ``alpha`` is not positive and finite or if ``angular_momentum`` is
        not a nonnegative integer.
    """
    if not np.isfinite(angular_momentum) or angular_momentum < 0 or int(angular_momentum) != angular_momentum:
        raise ValueError("angular_momentum must be a nonnegative integer.")
    # TODO: derive N_i from <chi_i|chi_i> = 1 and implement it here.
    raise NotImplementedError("Implement the fixed-l normalization constant from Problem 7d.")


def overlap_element_fixed_l(
    alpha_i: float | FloatArray,
    alpha_j: float | FloatArray,
    angular_momentum: int,
) -> float | FloatArray:
    """TODO for Problem 7a: overlap element for same-``l`` primitives.

    Parameters
    ----------
    alpha_i : float or FloatArray
        Exponent of the first primitive.
    alpha_j : float or FloatArray
        Exponent of the second primitive.
    angular_momentum : int
        Shared angular momentum quantum number ``l``.

    Returns
    -------
    float or FloatArray
        The overlap matrix element ``S_ij``.
    """
    # TODO: insert the closed-form result from Problem 7a after you have found N_i.
    raise NotImplementedError("Implement the fixed-l overlap element from Problem 7a/7d.")


def kinetic_element_fixed_l(
    alpha_i: float | FloatArray,
    alpha_j: float | FloatArray,
    angular_momentum: int,
) -> float | FloatArray:
    """TODO for Problem 7b: kinetic element for same-``l`` primitives."""
    # TODO: insert the closed-form result from Problem 7b after you have found N_i.
    raise NotImplementedError("Implement the fixed-l kinetic element from Problem 7b/7d.")


def nuclear_attraction_element_fixed_l(
    alpha_i: float | FloatArray,
    alpha_j: float | FloatArray,
    angular_momentum: int,
    nuclear_charge: float = 1.0,
) -> float | FloatArray:
    """TODO for Problem 7c: nuclear-attraction element for same-``l`` primitives.

    Use the general operator ``-Z / r`` with ``Z = nuclear_charge``.
    """
    # TODO: insert the closed-form result from Problem 7c after you have found N_i.
    raise NotImplementedError("Implement the fixed-l attraction element from Problem 7c/7d.")


def build_matrices_fixed_l(
    exponents: Iterable[float],
    angular_momentum: int,
    nuclear_charge: float = 1.0,
) -> tuple[FloatArray, FloatArray]:
    """Construct the fixed-``l`` matrices used in Problem 7e.

    Parameters
    ----------
    exponents : Iterable[float]
        Positive Gaussian exponents defining the fixed-``l`` trial basis.
    angular_momentum : int
        Shared angular momentum quantum number ``l``.
    nuclear_charge : float, optional
        Positive nuclear charge used in the one-electron Hamiltonian.

    Returns
    -------
    hamiltonian : FloatArray
        Symmetric Hamiltonian matrix ``H`` in the fixed-``l`` basis.
    overlap : FloatArray
        Symmetric overlap matrix ``S`` in the fixed-``l`` basis.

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

    # TODO: populate the fixed-l Hamiltonian and overlap matrices from the
    # same-angular-momentum matrix-element functions you derive in Problem 7.
    raise NotImplementedError("Assemble the fixed-l H and S matrices from your derived expressions.")


def solve_states_fixed_l(
    exponents: Iterable[float],
    angular_momentum: int,
    nuclear_charge: float = 1.0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Solve the fixed-``l`` generalized eigenvalue problem for Problem 7e.

    Parameters
    ----------
    exponents : Iterable[float]
        Positive Gaussian exponents defining the fixed-``l`` trial basis.
    angular_momentum : int
        Shared angular momentum quantum number ``l``.
    nuclear_charge : float, optional
        Positive nuclear charge used in the one-electron Hamiltonian.

    Returns
    -------
    eigenvalues : FloatArray
        Generalized eigenvalues in ascending order.
    eigenvectors : FloatArray
        Corresponding generalized eigenvectors stored columnwise.
    overlap : FloatArray
        Overlap matrix used in the generalized eigenvalue problem.
    """
    hamiltonian, overlap = build_matrices_fixed_l(
        exponents,
        angular_momentum,
        nuclear_charge=nuclear_charge,
    )
    eigenvalues, eigenvectors = eigh(hamiltonian, overlap)
    return eigenvalues, eigenvectors, overlap


def energy_objective_fixed_l(
    log_exponents: FloatArray,
    angular_momentum: int,
    state_index: int = 0,
    nuclear_charge: float = 1.0,
) -> float:
    """Evaluate a fixed-``l`` variational objective for Problem 7e.

    Parameters
    ----------
    log_exponents : FloatArray
        Logarithmic Gaussian exponents varied in the fixed-``l`` search.
    angular_momentum : int
        Shared angular momentum quantum number ``l``.
    state_index : int, optional
        Zero-based eigenvalue index to optimize within the fixed-``l`` subspace.
    nuclear_charge : float, optional
        Positive nuclear charge used in the one-electron Hamiltonian.

    Returns
    -------
    float
        Target fixed-``l`` variational energy, or a finite penalty for an
        invalid trial.
    """
    exponents = ordered_exponents_from_log_parameters(log_exponents)
    try:
        eigenvalues, _, _ = solve_states_fixed_l(
            exponents,
            angular_momentum,
            nuclear_charge=nuclear_charge,
        )
        energy = float(eigenvalues[state_index])
    except (ValueError, LinAlgError, FloatingPointError, IndexError):
        return 1.0e6
    if not np.isfinite(energy):
        return 1.0e6
    return energy


def optimize_exponents_fixed_l(
    n_primitives: int,
    angular_momentum: int,
    *,
    state_index: int = 0,
    nuclear_charge: float = 1.0,
    n_starts: int = 6,
    random_seed: int = 2026,
) -> BasisResult:
    """Optimize fixed-``l`` exponents for the Problem 7e energy comparison.

    Parameters
    ----------
    n_primitives : int
        Number of primitive Gaussian functions in the fixed-``l`` trial basis.
    angular_momentum : int
        Shared angular momentum quantum number ``l``.
    state_index : int, optional
        Zero-based eigenvalue index to optimize in the fixed-``l`` subspace.
    nuclear_charge : float, optional
        Positive nuclear charge used in the one-electron Hamiltonian.
    n_starts : int, optional
        Number of local-search starting points.
    random_seed : int, optional
        Seed used to generate reproducible perturbed starting points.

    Returns
    -------
    BasisResult
        Optimized exponents, coefficients, and target-state energy.

    Raises
    ------
    ValueError
        If ``n_primitives`` or ``n_starts`` is less than one, or if
        ``state_index`` is outside the current basis dimension.
    RuntimeError
        If no search produces a finite variational energy.
    """
    if n_primitives < 1:
        raise ValueError("n_primitives must be at least one.")
    if n_starts < 1:
        raise ValueError("n_starts must be at least one.")
    if state_index < 0 or state_index >= n_primitives:
        raise ValueError("state_index must refer to an eigenvalue within the chosen basis.")

    rng = np.random.default_rng(random_seed + 17 * n_primitives + angular_momentum)
    base = initial_log_exponents(n_primitives)
    starts = [base]
    for _ in range(n_starts - 1):
        starts.append(base + rng.normal(loc=0.0, scale=0.65, size=n_primitives))

    bounds = [(-8.0, 8.0)] * n_primitives
    best = None

    for start in starts:
        result = minimize(
            energy_objective_fixed_l,
            x0=start,
            args=(angular_momentum, state_index, nuclear_charge),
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
        raise RuntimeError("No fixed-l exponent optimization produced a finite energy.")

    exponents = ordered_exponents_from_log_parameters(best.x)
    eigenvalues, eigenvectors, _ = solve_states_fixed_l(
        exponents,
        angular_momentum,
        nuclear_charge=nuclear_charge,
    )

    return BasisResult(
        n_primitives=n_primitives,
        exponents=exponents,
        coefficients=eigenvectors[:, state_index],
        energy=float(eigenvalues[state_index]),
    )


def run_single_gaussian_check() -> None:
    """Run the analytic one-primitive validation specified in Problem 6a.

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


# Problem 7e note:
# Use angular_momentum = 0 for the s-type subspace and angular_momentum = 1
# for the p-type subspace. In the l = 0 calculation, the 2s estimate is the
# second lowest eigenvalue, so it only appears once the basis contains at least
# two linearly independent s-type primitives. In the l = 1 calculation, the 2p
# estimate is the lowest eigenvalue. Problem 7e asks you to plot both energy
# sequences versus basis size, include the exact hydrogenic reference line
# E_2s = E_2p = -1/8 hartree, and comment on how the finite-basis results
# compare with the exact hydrogenic Schroedinger prediction.
