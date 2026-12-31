"""A basic Hartree--Fock loop built from HW2 matrix elements.

Spin axis 0 is up and 1 is down. All coefficients and integrals are real.
UHF is the default; rhf=True constrains both spins to the same orbitals.
Only optional density damping is included; there is no DIIS or optimizer.
"""

from dataclasses import dataclass
from time import monotonic

import numpy as np

from .integrals import Integrals
from .model import Occupations


@dataclass(frozen=True)
class SCFSettings:
    """Controls for SCF iteration and convergence.

    Attributes:
        max_iterations (int): Positive iteration limit. Defaults to 200.
        energy_tolerance (float): Positive energy-change threshold in hartree. Defaults
            to 1e-10.
        density_tolerance (float): Positive maximum density-change threshold. Defaults
            to 1e-8.
        residual_tolerance (float): Positive maximum residual threshold. Defaults to
            1e-8.
        damping (float): Fraction of previous input density retained, in [0, 1).
            Defaults to 0.0.
    """
    max_iterations: int = 200
    energy_tolerance: float = 1e-10
    density_tolerance: float = 1e-8
    residual_tolerance: float = 1e-8
    damping: float = 0.0

    def __post_init__(self):
        """Validate and normalize the stored fields.

        Raises:
            ValueError: Iteration limits, tolerances, or damping are invalid.
        """
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int) or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer.")
        for name in ("energy_tolerance", "density_tolerance", "residual_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        if not np.isfinite(self.damping) or not 0 <= self.damping < 1:
            raise ValueError("damping must satisfy 0 <= damping < 1.")


def orthogonalizer(S):
    """X = U s^(-1/2) U.T, so X.T S X = I (symmetric orthogonalization).

    Args:
        S (numpy.ndarray): Real overlap matrix of shape (M, M).

    Returns:
        numpy.ndarray: Symmetric inverse square root of S, of shape (M, M).

    Raises:
        ValueError: If the largest overlap eigenvalue is nonpositive or the smallest is
            at most 1e-10 times the largest.
    """
    eigenvalues, U = np.linalg.eigh(S)
    if eigenvalues[-1] <= 0 or eigenvalues[0] <= 1e-10 * eigenvalues[-1]:
        raise ValueError("The basis is linearly dependent or nearly so; remove redundant primitives.")
    return (U / np.sqrt(eigenvalues)) @ U.T


def solve_orbitals(F, X):
    """Transform F C = S C epsilon into an ordinary symmetric eigenproblem.

    Args:
        F (numpy.ndarray): One real symmetric Fock matrix of shape (M, M), in hartree.
        X (numpy.ndarray): Orthogonalization matrix of shape (M, M), satisfying X.T @ S
            @ X = I.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Ascending orbital energies of shape (M,) in
            hartree and S-orthonormal coefficients of shape (M, M).
    """
    epsilon, C_orthogonal = np.linalg.eigh(X.T @ F @ X)
    return epsilon, X @ C_orthogonal


def occupation_numbers(occupations: Occupations, M):
    """Construct occupation arrays for the two spin sectors.

    Args:
        occupations (Occupations): Occupied molecular-orbital indices for each spin.
        M (int): Number of spatial basis functions.

    Returns:
        numpy.ndarray: Zero/one occupation array of shape (2, M).

    Raises:
        ValueError: If the occupations do not fit the available orbitals.
    """
    n = np.zeros((2, M))
    for spin in (0, 1):
        n[spin, list(occupations.indices(spin, M))] = 1.0
    return n


def density_matrices(C, occupations: Occupations):
    """P^sigma_mu,nu = sum_p n_p,sigma C_mu,p,sigma C_nu,p,sigma.

    Args:
        C (numpy.ndarray): Real orbital coefficients of shape (2, M, M); columns are
            orbitals and spin 0 is up, spin 1 down.
        occupations (Occupations): Occupied molecular-orbital indices for each spin.

    Returns:
        numpy.ndarray: Spin densities of shape (2, M, M).

    Raises:
        ValueError: If the occupations do not fit the coefficient arrays.
    """
    n = occupation_numbers(occupations, C.shape[1])
    return np.array([(C[spin] * n[spin]) @ C[spin].T for spin in (0, 1)])


def validate_rhf_occupations(occupations: Occupations, M):
    """Closed-shell RHF pairs every occupied spatial orbital.

    Args:
        occupations (Occupations): Occupied molecular-orbital indices for each spin.
        M (int): Number of spatial basis functions.

    Raises:
        ValueError: If occupations do not fit or the two spins occupy different spatial-
            orbital indices.
    """
    if set(occupations.indices(0, M)) != set(occupations.indices(1, M)):
        raise ValueError("RHF requires identical occupied orbital indices for both spins (closed shell).")


def make_initial_guess(integrals: Integrals, occupations: Occupations, rotation=0.0, *, rhf=False):
    """Core-Hamiltonian orbitals, optionally with opposite spin rotations.

    rotation is an angle in radians mixing the last occupied and first
    unoccupied orbital. It seeds different spatial distributions while
    preserving S-orthonormality and both spin populations.
    In RHF, both spins receive the same rotation instead.

    Args:
        integrals (Integrals): Fixed matrix elements and nuclear repulsion for this
            geometry and basis.
        occupations (Occupations): Occupied molecular-orbital indices for each spin.
        rotation (float): Initial occupied/virtual mixing angle in radians. Defaults to
            0.0.
        rhf (bool): Whether to enforce closed-shell RHF. Defaults to False for UHF.

    Returns:
        numpy.ndarray: S-orthonormal coefficients of shape (2, M, M).

    Raises:
        ValueError: If the rotation is nonfinite, the basis is nearly dependent,
            occupations do not fit, or RHF occupations are unpaired.
    """
    if not np.isfinite(rotation):
        raise ValueError("rotation must be finite.")
    if rhf:
        validate_rhf_occupations(occupations, len(integrals.S))
    X = orthogonalizer(integrals.S)
    _, C_core = solve_orbitals(integrals.h, X)
    C = np.array([C_core.copy(), C_core.copy()])
    M = len(integrals.S)
    for spin in (0, 1):
        occupied = occupations.indices(spin, M)
        empty = [p for p in range(M) if p not in occupied]
        if occupied and empty:
            i, a = occupied[-1], empty[0]
            angle = rotation if rhf or spin == 0 else -rotation
            ci, ca = C[spin, :, i].copy(), C[spin, :, a].copy()
            C[spin, :, i] = np.cos(angle) * ci + np.sin(angle) * ca
            C[spin, :, a] = -np.sin(angle) * ci + np.cos(angle) * ca
    return C


def fock_matrices(integrals: Integrals, P, *, rhf=False):
    """Direct sums: F^sigma = h + J[P_total] - K[P^sigma].

    For RHF, P^up = P^down = P_total/2, so build h + J - K/2 once
    and copy it into both spin slots of the usual result array.
    Accumulate scalar Coulomb J and exchange K for each matrix entry.

    Args:
        integrals (Integrals): Fixed matrix elements and nuclear repulsion for this
            geometry and basis.
        P (numpy.ndarray): Spin densities of shape (2, M, M).
        rhf (bool): Whether to enforce closed-shell RHF. Defaults to False for UHF.

    Returns:
        numpy.ndarray: Fock matrices of shape (2, M, M), identical between spins in RHF.

    Raises:
        ValueError: If rhf=True and the two spin densities differ.
    """
    if rhf and not np.array_equal(P[0], P[1]):
        raise ValueError("RHF requires identical spin densities.")
    M = len(integrals.S)
    P_total = P[0] + P[1]
    F = np.empty((2, M, M))
    h = integrals.h
    for spin in ((0,) if rhf else (0, 1)):
        for mu in range(M):
            for nu in range(M):
                J = 0.0
                K = 0.0
                for lam in range(M):
                    for kap in range(M):
                        J += P_total[lam, kap] * integrals.eri[mu, nu, lam, kap]
                        K += P[spin, lam, kap] * integrals.eri[mu, lam, nu, kap]
                F[spin, mu, nu] = h[mu, nu] + J - K
    if rhf:
        F[1] = F[0]
    return F


def total_energy(integrals: Integrals, P, F):
    """P and F must describe the SAME density; include E_NN exactly once.

    Args:
        integrals (Integrals): Fixed matrix elements and nuclear repulsion for this
            geometry and basis.
        P (numpy.ndarray): Spin densities of shape (2, M, M).
        F (numpy.ndarray): Spin Fock matrices of shape (2, M, M), in hartree.

    Returns:
        float: Electronic energy plus nuclear repulsion, in hartree.
    """
    return float(integrals.E_NN + 0.5 * np.sum(P * (integrals.h + F)))


def residuals(S, P, F):
    """Evaluate the SCF commutator residual in each spin sector.

    Args:
        S (numpy.ndarray): Real overlap matrix of shape (M, M).
        P (numpy.ndarray): Spin densities of shape (2, M, M).
        F (numpy.ndarray): Spin Fock matrices of shape (2, M, M), in hartree.

    Returns:
        numpy.ndarray: F @ P @ S - S @ P @ F for each spin, of shape (2, M, M).
    """
    return np.array([F[s] @ P[s] @ S - S @ P[s] @ F[s] for s in (0, 1)])


def spin_squared(C, S, occupations: Occupations):
    """<S^2> = M_S^2 + N/2 - sum_ij |<psi_i^up|psi_j^down>|^2.

    Args:
        C (numpy.ndarray): Real orbital coefficients of shape (2, M, M); columns are
            orbitals and spin 0 is up, spin 1 down.
        S (numpy.ndarray): Real overlap matrix of shape (M, M).
        occupations (Occupations): Occupied molecular-orbital indices for each spin.

    Returns:
        float: Total spin-squared expectation in units of hbar^2.

    Raises:
        ValueError: If the occupations do not fit the available orbitals.
    """
    up = C[0][:, list(occupations.indices(0, len(S)))]
    down = C[1][:, list(occupations.indices(1, len(S)))]
    cross_overlap = up.T @ S @ down
    return float(occupations.m_s**2 + occupations.n_electrons / 2
                 - np.sum(cross_overlap**2))


@dataclass(frozen=True)
class SCFIteration:
    """Diagnostics for one completed SCF update.

    Attributes:
        iteration (int): Iteration number, starting at one.
        energy (float): Total energy of the current orbital state, in hartree.
        energy_change (float): Absolute change in total energy, in hartree.
        density_change (float): Largest absolute orbital-density entry change.
        residual (float): Largest absolute entry of the SCF commutator residual.
    """
    iteration: int
    energy: float
    energy_change: float
    density_change: float
    residual: float


@dataclass(frozen=True)
class SCFResult:
    """Final SCF state, including unsuccessful attempts.

    Attributes:
        converged (bool): Whether the final state passed all convergence criteria.
        message (str): Convergence or iteration-limit status.
        energy (float): Total energy of the current orbital state, in hartree.
        electronic_energy (float): Total energy minus nuclear repulsion, in hartree.
        coefficients (numpy.ndarray): Real orbital coefficients of shape (2, M, M);
            columns are orbitals and spin 0 is up, spin 1 down.
        densities (numpy.ndarray): Spin densities of shape (2, M, M).
        fock (numpy.ndarray): Spin Fock matrices of shape (2, M, M), in hartree.
        orbital_energies (numpy.ndarray): Fock expectations of shape (2, M), in hartree;
            eigenvalues at convergence.
        occupations (numpy.ndarray): Zero/one occupations of shape (2, M).
        spin_squared (float): Total spin-squared expectation in units of hbar^2.
        history (tuple[SCFIteration, ...]): Diagnostics in iteration order.
    """
    converged: bool
    message: str
    energy: float
    electronic_energy: float
    coefficients: np.ndarray
    densities: np.ndarray
    fock: np.ndarray
    orbital_energies: np.ndarray
    occupations: np.ndarray
    spin_squared: float
    history: tuple[SCFIteration, ...]


def initialize_coefficients(integrals: Integrals, occupations: Occupations,
                            initial_coefficients=None, *, rhf=False):
    """Create or copy initial orbitals and validate their occupations and overlap.

    Return a new (2, M, M) array. Supplied coefficients are never modified.
    RHF requires paired occupations and identical spatial orbitals.

    Args:
        integrals (Integrals): Fixed matrix elements and nuclear repulsion for this
            geometry and basis.
        occupations (Occupations): Occupied molecular-orbital indices for each spin.
        initial_coefficients (array_like | None): Initial coefficients of shape (2, M,
            M). None selects the core-Hamiltonian guess.
        rhf (bool): Whether to enforce closed-shell RHF. Defaults to False for UHF.

    Returns:
        numpy.ndarray: Validated copy or new guess of shape (2, M, M).

    Raises:
        ValueError: If coefficients have invalid shape, nonfinite entries, or fail
            S-orthonormality; if occupations do not fit; or if the RHF constraints are
            violated.
    """
    S = integrals.S
    M = len(S)
    occupation_numbers(occupations, M)  # Validate both spin sectors.
    if rhf:
        validate_rhf_occupations(occupations, M)
    C = (make_initial_guess(integrals, occupations, rhf=rhf) if initial_coefficients is None
         else np.array(initial_coefficients, dtype=float, copy=True))
    if C.shape != (2, M, M) or not np.isfinite(C).all():
        raise ValueError(f"Initial coefficients must have shape (2, {M}, {M}) and be finite.")
    if rhf:
        if not np.allclose(C[0], C[1], atol=1e-12, rtol=0):
            raise ValueError("RHF requires identical initial spin coefficients; use make_initial_guess(..., rhf=True).")
        C[1] = C[0]
    for spin in (0, 1):
        if not np.allclose(C[spin].T @ S @ C[spin], np.eye(M), atol=1e-9, rtol=0):
            raise ValueError("Initial coefficients must satisfy C.T S C = I for each spin.")
    return C


def update_orbitals(F, X, *, rhf=False):
    """Solve the Fock eigenproblems and return new (2, M, M) coefficients.

    RHF uses one shared Fock matrix, supplied in both spin slots.
    Occupied orbitals are selected separately by density_matrices.

    Args:
        F (numpy.ndarray): Spin Fock matrices of shape (2, M, M), in hartree.
        X (numpy.ndarray): Orthogonalization matrix of shape (M, M), satisfying X.T @ S
            @ X = I.
        rhf (bool): Whether to enforce closed-shell RHF. Defaults to False for UHF.

    Returns:
        numpy.ndarray: New orbital coefficients of shape (2, M, M).
    """
    C = np.empty((2, len(X), len(X)))
    for spin in ((0,) if rhf else (0, 1)):
        _, C[spin] = solve_orbitals(F[spin], X)
    if rhf:
        C[1] = C[0]
    return C


def iteration_diagnostics(iteration, S, P, F, energy, previous_density, previous_energy):
    """Compare successive orbital states and measure their SCF residual.

    P, F, and energy must describe the same new state. previous_density is
    the previous orbital density, not the damped input used to build F_input.

    Args:
        iteration (int): Iteration number, starting at one.
        S (numpy.ndarray): Real overlap matrix of shape (M, M).
        P (numpy.ndarray): Spin densities of shape (2, M, M).
        F (numpy.ndarray): Spin Fock matrices of shape (2, M, M), in hartree.
        energy (float): Total energy of the current orbital state, in hartree.
        previous_density (numpy.ndarray): Previous orbital density of shape (2, M, M),
            before damping.
        previous_energy (float): Previous orbital-state total energy, in hartree.

    Returns:
        SCFIteration: Energy change, density change, and maximum absolute residual.
    """
    delta_energy = abs(energy - previous_energy)
    delta_density = float(np.max(np.abs(P - previous_density)))
    residual = float(np.max(np.abs(residuals(S, P, F))))
    return SCFIteration(iteration, energy, delta_energy, delta_density, residual)


def has_converged(step: SCFIteration, settings: SCFSettings):
    """Require energy change, density change, and residual to pass together.

    Args:
        step (SCFIteration): Changes and residual measured for the current iteration.
        settings (SCFSettings): Positive convergence thresholds.

    Returns:
        bool: True only if all three convergence tolerances are satisfied.
    """
    return (step.energy_change < settings.energy_tolerance
            and step.density_change < settings.density_tolerance
            and step.residual < settings.residual_tolerance)


def mix_densities(P, P_input, damping):
    """Return (1-damping)*P + damping*P_input for the next Fock build.

    Neither input is modified. Use the orbital density P for reported
    energies; this mixed density only guides the next iteration.
    SCFSettings validates 0 <= damping < 1.

    Args:
        P (numpy.ndarray): Spin densities of shape (2, M, M).
        P_input (numpy.ndarray): Previous input density of shape (2, M, M), possibly
            already mixed.
        damping (float): Fraction of the previous input density retained; must satisfy 0
            <= damping < 1.

    Returns:
        numpy.ndarray: Mixed density of shape (2, M, M) for the next Fock build.
    """
    return (1 - damping) * P + damping * P_input


def orbital_energy_expectations(C, F):
    """Return <psi_p^sigma|F^sigma|psi_p^sigma> for each spin and orbital.

    These are Fock eigenvalues at convergence, but only expectation values
    if the SCF iteration did not converge.

    Args:
        C (numpy.ndarray): Real orbital coefficients of shape (2, M, M); columns are
            orbitals and spin 0 is up, spin 1 down.
        F (numpy.ndarray): Spin Fock matrices of shape (2, M, M), in hartree.

    Returns:
        numpy.ndarray: Orbital Fock expectations of shape (2, M), in hartree.
    """
    return np.array([np.diag(C[s].T @ F[s] @ C[s]) for s in (0, 1)])


def build_scf_result(integrals: Integrals, occupations: Occupations,
                     C, P, F, energy, history, converged):
    """Package one consistent final orbital state and its diagnostics.

    Args:
        integrals (Integrals): Fixed matrix elements and nuclear repulsion for this
            geometry and basis.
        occupations (Occupations): Occupied molecular-orbital indices for each spin.
        C (numpy.ndarray): Real orbital coefficients of shape (2, M, M); columns are
            orbitals and spin 0 is up, spin 1 down.
        P (numpy.ndarray): Spin densities of shape (2, M, M).
        F (numpy.ndarray): Spin Fock matrices of shape (2, M, M), in hartree.
        energy (float): Total energy of the current orbital state, in hartree.
        history (Sequence[SCFIteration]): Completed iteration diagnostics in
            chronological order.
        converged (bool): Whether the final state passed all convergence criteria.

    Returns:
        SCFResult: Final state, with arrays retained by reference and history stored as
            a tuple.
    """
    message = "Converged." if converged else "Maximum iterations reached without convergence."
    return SCFResult(
        converged, message, energy, energy - integrals.E_NN,
        C, P, F, orbital_energy_expectations(C, F),
        occupation_numbers(occupations, len(integrals.S)),
        spin_squared(C, integrals.S, occupations), tuple(history))


def run_hf(integrals: Integrals, occupations: Occupations,
            settings: SCFSettings | None = None, initial_coefficients=None,
            progress=None, *, rhf=False) -> SCFResult:
    """Iterate UHF by default, or closed-shell RHF with rhf=True.

    RHF requires paired occupations and identical initial spin coefficients.
    It builds and diagonalizes one shared Fock matrix at every step; returned
    arrays retain both spin slots, with identical entries in RHF.

    All returned densities come from the returned occupied orbitals. Energy,
    Fock matrices, and residuals are rebuilt from that same density. Damping
    affects only the density used to generate the next orbital update.
    Optional progress(message) reports energy and convergence diagnostics
    after each iteration, plus startup and final convergence status.

    Args:
        integrals (Integrals): Fixed matrix elements and nuclear repulsion for this
            geometry and basis.
        occupations (Occupations): Occupied molecular-orbital indices for each spin.
        settings (SCFSettings | None): Iteration controls. None uses the default
            settings.
        initial_coefficients (array_like | None): Initial coefficients of shape (2, M,
            M). None selects the core-Hamiltonian guess.
        progress (Callable[[str], None] | None): Optional progress callback. Defaults to
            None for silent execution.
        rhf (bool): Whether to enforce closed-shell RHF. Defaults to False for UHF.

    Returns:
        SCFResult: Consistent final orbital state and history. Exhausting the iteration
            limit returns converged=False rather than raising an error.

    Raises:
        ValueError: If the overlap is nearly dependent, occupations are invalid, or the
            initial coefficients fail validation.
    """
    settings = settings or SCFSettings()
    S = integrals.S
    # Prepare the overlap transformation and initial orbitals.
    X = orthogonalizer(S)
    C = initialize_coefficients(integrals, occupations, initial_coefficients, rhf=rhf)

    if progress is not None:
        started = monotonic()
        progress(f"SCF ({'RHF' if rhf else 'UHF'}): building initial Fock matrices; maximum {settings.max_iterations} iterations. "
                 f"Tolerances: |dE|<{settings.energy_tolerance:.1e}, "
                 f"max|dP|<{settings.density_tolerance:.1e}, residual<{settings.residual_tolerance:.1e}")
    P = density_matrices(C, occupations)
    F = fock_matrices(integrals, P, rhf=rhf)
    energy = total_energy(integrals, P, F)
    if progress is not None:
        progress(f"SCF initial: E_total={energy:.10f} Eh; elapsed {monotonic() - started:.1f} s")
    P_input = P.copy()
    history = []
    converged = False

    for iteration in range(1, settings.max_iterations + 1):
        # Build the Fock matrices and update the orbitals.
        F_input = fock_matrices(integrals, P_input, rhf=rhf)
        C = update_orbitals(F_input, X, rhf=rhf)

        # Evaluate the new orbital density and its consistent energy.
        P_new = density_matrices(C, occupations)
        F_new = fock_matrices(integrals, P_new, rhf=rhf)
        energy_new = total_energy(integrals, P_new, F_new)

        # Check convergence against the previous orbital state.
        step = iteration_diagnostics(iteration, S, P_new, F_new, energy_new, P, energy)
        history.append(step)
        if progress is not None:
            progress(f"SCF {iteration}/{settings.max_iterations}: E_total={energy_new:.10f} Eh, "
                     f"|dE|={step.energy_change:.2e}, max|dP|={step.density_change:.2e}, "
                     f"residual={step.residual:.2e}; elapsed {monotonic() - started:.1f} s")
        P, F, energy = P_new, F_new, energy_new
        if has_converged(step, settings):
            converged = True
            break
        P_input = mix_densities(P, P_input, settings.damping)

    result = build_scf_result(integrals, occupations, C, P, F, energy, history, converged)
    if progress is not None:
        progress(f"SCF: {result.message} Iterations: {len(history)}; elapsed {monotonic() - started:.1f} s")
    return result
