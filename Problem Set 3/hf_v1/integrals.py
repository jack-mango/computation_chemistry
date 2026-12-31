"""The finite Gaussian sums from HW2, in atomic units and chemistry notation.

This deliberately uses explicit loops and HW2's Boys-function recurrence.
Terms with exactly zero coefficients are skipped; no numerical screening
threshold or permutation-based storage is used.
"""

from dataclasses import dataclass
from time import monotonic
from itertools import product
from math import comb, erf, exp, gamma, pi, prod, sqrt

import numpy as np

from .model import Molecule, PrimitiveGaussian, Powers, Vector3


@dataclass(frozen=True)
class Gaussian:
    """A primitive with its center resolved for one geometry.

    Attributes:
        exponent (float): Gaussian exponent in bohr^-2.
        powers (Powers): Three nonnegative Cartesian polynomial powers.
        center (Vector3): Cartesian center in bohr.
    """

    exponent: float
    powers: Powers
    center: Vector3

    @property
    def normalization(self):
        """Calculate the Cartesian Gaussian normalization factor.

        Returns:
            float: Prefactor that makes the primitive spatial overlap with itself equal to
                one.
        """
        alpha = self.exponent
        denominator = prod(odd_double_factorial(2 * a - 1) for a in self.powers)
        return (2 * alpha / pi) ** 0.75 * sqrt((4 * alpha) ** sum(self.powers) / denominator)


def resolve_basis(molecule: Molecule, basis: tuple[PrimitiveGaussian, ...]):
    """Look up attached centers once, before evaluating any matrix elements.

    Args:
        molecule (Molecule): Nuclear charges and coordinates in bohr.
        basis (tuple[PrimitiveGaussian, ...]): Ordered, nonempty spatial basis.

    Returns:
        tuple[Gaussian, ...]: Primitives with explicit centers, in the original basis
            order.

    Raises:
        ValueError: If the basis is empty or an attached center is invalid.
    """
    if not basis:
        raise ValueError("The basis must contain at least one primitive.")
    return tuple(Gaussian(b.exponent, b.powers, b.center.resolve(molecule)) for b in basis)


def odd_double_factorial(n):
    """Includes the convention (-1)!! = 1.

    Args:
        n (int): Odd integer greater than or equal to -1.

    Returns:
        int: Odd double factorial, including (-1)!! = 1.
    """
    return prod(range(n, 0, -2))


def multi_indices(upper):
    """All vector indices 0 <= index[j] <= upper[j], componentwise.

    Args:
        upper (Sequence[int]): Inclusive nonnegative upper bound for each index
            component.

    Returns:
        Iterator[tuple[int, ...]]: All componentwise indices from zero through upper,
            inclusive.
    """
    return product(*(range(n + 1) for n in upper))


def gaussian_moment(n, p):
    """HW2 useful identity: integral x**n exp(-p*x**2) dx on the real line.

    Args:
        n (int): Nonnegative polynomial power.
        p (float): Positive combined Gaussian exponent in bohr^-2.

    Returns:
        float: Unnormalized moment over the real line; zero for odd n.
    """
    if n % 2:
        return 0.0
    return gamma((n + 1) / 2) / p ** ((n + 1) / 2)


def product_coefficients(a, b, P_minus_A, P_minus_B):
    """HW2 1b: (x-A)^a (x-B)^b = sum_n c[n] (x-P)^n.

    Args:
        a (int): Nonnegative polynomial power of the corresponding Gaussian.
        b (int): Nonnegative polynomial power of the corresponding Gaussian.
        P_minus_A (float): Product-center displacement from the first center, in bohr.
        P_minus_B (float): Product-center displacement from the second center, in bohr.

    Returns:
        numpy.ndarray: Expansion coefficients c[n], of length a + b + 1.
    """
    c = np.zeros(a + b + 1)
    for n in range(a + b + 1):
        for i in range(max(0, n - b), min(a, n) + 1):
            c[n] += (comb(a, i) * comb(b, n - i)
                     * P_minus_A ** (a - i) * P_minus_B ** (b - n + i))
    return c


def gaussian_product(a: Gaussian, b: Gaussian):
    """HW2 1a-b: return p, P, exp(-Delta_AB), and the three c[n] arrays.

    Args:
        a (Gaussian): First primitive.
        b (Gaussian): Second primitive.

    Returns:
        tuple: Combined exponent p, product center P of shape (3,), exponential
            prefactor, and three polynomial coefficient arrays.
    """
    alpha, beta = a.exponent, b.exponent
    A, B = np.array(a.center), np.array(b.center)
    p = alpha + beta
    P = (alpha * A + beta * B) / p
    prefactor = exp(-alpha * beta / p * np.dot(A - B, A - B))
    c = tuple(product_coefficients(a.powers[j], b.powers[j], P[j] - A[j], P[j] - B[j])
              for j in range(3))
    return p, P, prefactor, c


def overlap_raw(a: Gaussian, b: Gaussian):
    """HW2 1c: overlap before multiplying the two normalization constants.

    Args:
        a (Gaussian): First primitive.
        b (Gaussian): Second primitive.

    Returns:
        float: Overlap without either normalization factor.
    """
    p, P, prefactor, c = gaussian_product(a, b)
    return prefactor * prod(sum(c[j][n] * gaussian_moment(n, p) for n in range(len(c[j])))
                            for j in range(3))


def overlap(a: Gaussian, b: Gaussian):
    """Evaluate the overlap of two normalized primitives.

    Args:
        a (Gaussian): First primitive.
        b (Gaussian): Second primitive.

    Returns:
        float: Dimensionless overlap of normalized primitives.
    """
    return a.normalization * b.normalization * overlap_raw(a, b)


def kinetic(a: Gaussian, b: Gaussian):
    """HW2 1f-g: the Laplacian gives overlaps with powers b, b+2, b-2.

    Shifted overlaps stay UNNORMALIZED; all terms use the original N_a N_b.

    Args:
        a (Gaussian): First primitive.
        b (Gaussian): Second primitive.

    Returns:
        float: Normalized matrix element of -Laplacian/2, in hartree.
    """
    beta = b.exponent
    value = beta * (2 * sum(b.powers) + 3) * overlap_raw(a, b)
    for j in range(3):
        raised = list(b.powers)
        raised[j] += 2
        value -= 2 * beta**2 * overlap_raw(a, Gaussian(beta, tuple(raised), b.center))
        if b.powers[j] >= 2:
            lowered = list(b.powers)
            lowered[j] -= 2
            value -= (b.powers[j] * (b.powers[j] - 1) / 2
                      * overlap_raw(a, Gaussian(beta, tuple(lowered), b.center)))
    return a.normalization * b.normalization * value


def boys(n, T):
    """HW2 4: F_n(T) = integral_0^1 t^(2n) exp(-T*t^2) dt.

    Use upward recurrence from the error-function expression for F_0 when
    T >= n+1. Otherwise recur downward, extending the starting order until
    the propagated bound on the omitted tail is below 1e-16 of the result.

    Args:
        n (int): Nonnegative Boys-function order.
        T (float): Nonnegative finite, dimensionless Boys-function argument.

    Returns:
        float: Boys function F_n(T).

    Raises:
        ValueError: If n is not a finite nonnegative integer or T is nonfinite or
            negative.
    """
    if not np.isfinite(n) or n < 0 or int(n) != n or not np.isfinite(T) or T < 0:
        raise ValueError("Boys functions require integer n >= 0 and finite T >= 0.")
    n = int(n)
    if T == 0:
        return 1.0 / (2 * n + 1)

    if T >= n + 1:
        value = 0.5 * sqrt(pi) / sqrt(T) * erf(sqrt(T))
        exp_minus_T = exp(-T)
        for k in range(n):
            # HW2 4b: F_(k+1) = ((2k+1) F_k - exp(-T)) / (2T).
            value = 0.5 * ((2 * k + 1) * value - exp_minus_T) / T
        return value

    # Scale out exp(-T): G_k = exp(T) F_k, so the downward recurrence is
    # G_k = (2T G_(k+1) + 1)/(2k+1). Starting G_m at zero omits a positive
    # tail bounded by G_m <= 1/(2m+1-2T), for m > T-1/2.
    m = n + 16
    while True:
        value = 0.0
        tail_bound = 1.0 / (2 * m + 1 - 2 * T)
        for k in range(m - 1, n - 1, -1):
            factor = 2 * T / (2 * k + 1)
            value = factor * value + 1.0 / (2 * k + 1)
            tail_bound *= factor
        if tail_bound <= 1e-16 * value:
            return exp(-T) * value
        m += 16


def auxiliary_j(n, p, P, C):
    """HW2 2: J_n(p,P,C), the unnormalized nuclear-attraction auxiliary.

    Here m counts HALF the even moment power: 0 <= m_j <= floor(n_j/2).
    The coefficient contains the displacement and p factors explicitly;
    see HF_V1_MATH_NOTES.md for the relation to the D in HW2 2c and 2e.

    Args:
        n (tuple[int, int, int]): Nonnegative Cartesian polynomial powers.
        p (float): Positive combined Gaussian exponent in bohr^-2.
        P (array_like): First Gaussian product center, with shape (3,), in bohr.
        C (array_like): Coulomb center, with shape (3,), in bohr.

    Returns:
        float: Unnormalized polynomial-Gaussian Coulomb integral J_n(p, P, C).
    """
    displacement = np.asarray(C) - np.asarray(P)
    T = p * np.dot(displacement, displacement)
    N = sum(n)
    value = 0.0
    for m in multi_indices(tuple(nj // 2 for nj in n)):
        M = sum(m)
        D = prod(comb(n[j], 2 * m[j]) * odd_double_factorial(2 * m[j] - 1)
                 / (2 * p) ** m[j] * displacement[j] ** (n[j] - 2 * m[j])
                 for j in range(3))
        if D == 0:
            continue
        value += D * sum((-1) ** k * comb(M, k) * boys(N - 2 * M + k, T)
                         for k in range(M + 1))
    return 2 * pi / p * value


def nuclear_attraction(a: Gaussian, b: Gaussian, charge, C):
    """HW2 2b: attraction to ONE nucleus. The caller sums over all nuclei.

    Args:
        a (Gaussian): First primitive.
        b (Gaussian): Second primitive.
        charge (int): Positive nuclear charge in units of the proton charge.
        C (array_like): Coulomb center, with shape (3,), in bohr.

    Returns:
        float: Normalized attraction matrix element for one nucleus, in hartree.
    """
    p, P, prefactor, c = gaussian_product(a, b)
    value = 0.0
    for n in multi_indices(tuple(len(cj) - 1 for cj in c)):
        c_n = prod(c[j][n[j]] for j in range(3))
        if c_n == 0:
            continue
        value += c_n * auxiliary_j(n, p, P, C)
    return -charge * a.normalization * b.normalization * prefactor * value


def relative_coefficient(n, ell, k, p, q):
    """HW2 3c: A_{n,ell,k} in (v+q*w/(p+q))^n (v-p*w/(p+q))^ell.

    Args:
        n (int): Nonnegative polynomial power.
        ell (int): Nonnegative polynomial power of the second factor.
        k (int): Relative-coordinate power between zero and n + ell.
        p (float): Positive combined Gaussian exponent in bohr^-2.
        q (float): Positive second combined Gaussian exponent in bohr^-2.

    Returns:
        float: Coefficient of v^(n + ell - k) w^k in the relative-coordinate expansion.
    """
    return sum(comb(n, i) * comb(ell, k - i)
               * (q / (p + q)) ** i * (-p / (p + q)) ** (k - i)
               for i in range(max(0, k - ell), min(n, k) + 1))


def auxiliary_k(n, ell, p, P, q, Q):
    """HW2 3b-c: integrate v, then reuse precisely the same J routine.

    Args:
        n (tuple[int, int, int]): Nonnegative Cartesian polynomial powers.
        ell (tuple[int, int, int]): Nonnegative Cartesian polynomial powers.
        p (float): Positive combined Gaussian exponent in bohr^-2.
        P (array_like): First Gaussian product center, with shape (3,), in bohr.
        q (float): Positive second combined Gaussian exponent in bohr^-2.
        Q (array_like): Second Gaussian product center, with shape (3,), in bohr.

    Returns:
        float: Unnormalized two-electron auxiliary integral.
    """
    rho = p * q / (p + q)
    Delta = np.asarray(P) - np.asarray(Q)
    value = 0.0
    for k in multi_indices(tuple(n[j] + ell[j] for j in range(3))):
        B = prod(relative_coefficient(n[j], ell[j], k[j], p, q)
                 * gaussian_moment(n[j] + ell[j] - k[j], p + q)
                 for j in range(3))
        if B == 0:
            continue
        value += B * auxiliary_j(k, rho, Delta, (0.0, 0.0, 0.0))
    return value


def electron_repulsion(a: Gaussian, b: Gaussian, c: Gaussian, d: Gaussian):
    """HW2 3a: (ab|cd); a,b share r1 and c,d share r2.

    Args:
        a (Gaussian): First primitive.
        b (Gaussian): Second primitive.
        c (Gaussian): Third primitive.
        d (Gaussian): Fourth primitive.

    Returns:
        float: Normalized electron-repulsion integral (ab|cd), in hartree.
    """
    p, P, prefactor_ab, c_ab = gaussian_product(a, b)
    q, Q, prefactor_cd, c_cd = gaussian_product(c, d)
    value = 0.0
    for n in multi_indices(tuple(len(cj) - 1 for cj in c_ab)):
        c_n = prod(c_ab[j][n[j]] for j in range(3))
        if c_n == 0:
            continue
        for ell in multi_indices(tuple(len(cj) - 1 for cj in c_cd)):
            c_ell = prod(c_cd[j][ell[j]] for j in range(3))
            if c_ell == 0:
                continue
            value += c_n * c_ell * auxiliary_k(n, ell, p, P, q, Q)
    normalization = a.normalization * b.normalization * c.normalization * d.normalization
    return normalization * prefactor_ab * prefactor_cd * value


@dataclass(frozen=True)
class Integrals:
    """Spatial-basis matrix elements, independent of orbital occupations.

    Arrays produced by build_integrals are read-only.

    Attributes:
        S (numpy.ndarray): Real overlap matrix of shape (M, M).
        T (numpy.ndarray): Kinetic matrix of shape (M, M), in hartree.
        V_by_nucleus (numpy.ndarray): Attraction matrices of shape (n_nuclei, M, M), in
            hartree.
        V (numpy.ndarray): Total nuclear-attraction matrix of shape (M, M), in hartree.
        h (numpy.ndarray): T + V, of shape (M, M), in hartree.
        eri (numpy.ndarray): Chemistry-order integrals (mu nu|lambda kappa) of shape (M,
            M, M, M), in hartree.
        E_NN (float): Nuclear repulsion energy in hartree, added once to total energy.
    """

    S: np.ndarray
    T: np.ndarray
    V_by_nucleus: np.ndarray
    V: np.ndarray
    h: np.ndarray
    eri: np.ndarray
    E_NN: float


def build_integrals(molecule: Molecule, basis: tuple[PrimitiveGaussian, ...],
                    progress=None) -> Integrals:
    """Unpack physical data, then assemble S, T, V, and (mu nu|lambda kappa).

    Evaluate one triangle of each real symmetric one-electron matrix and
    mirror it. Evaluate each unique real-orbital ERI once, then fill its eight
    symmetry permutations in the full array used by the Fock sums.
    No parity-based skipping or numerical screening is used in assembly.
    Optional progress(message) receives counts and elapsed time about every
    five seconds and at completion of the one-electron and unique-ERI stages.

    Args:
        molecule (Molecule): Nuclear charges and coordinates in bohr.
        basis (tuple[PrimitiveGaussian, ...]): Ordered, nonempty spatial basis.
        progress (Callable[[str], None] | None): Optional progress callback. Defaults to
            None for silent execution.

    Returns:
        Integrals: Spatial-basis matrix elements with read-only arrays and separate
            nuclear repulsion.

    Raises:
        ValueError: If the basis is empty or an attached center is invalid.
    """
    functions = resolve_basis(molecule, basis)
    M = len(functions)
    pairs = [(mu, nu) for mu in range(M) for nu in range(mu + 1)]
    n_unique = len(pairs) * (len(pairs) + 1) // 2
    if progress is not None:
        started = last_report = monotonic()
        progress(f"Integral assembly: S, T, V and {n_unique:,} unique ERIs "
                 f"({M**4:,} array entries) for {M} basis functions; starting.")
    S = np.zeros((M, M))
    T = np.zeros((M, M))
    V_by_nucleus = np.zeros((molecule.n_nuclei, M, M))
    eri = np.zeros((M, M, M, M))

    for pair_index, (mu, nu) in enumerate(pairs, start=1):
        a, b = functions[mu], functions[nu]
        S[mu, nu] = S[nu, mu] = overlap(a, b)
        T[mu, nu] = T[nu, mu] = kinetic(a, b)
        for A, nucleus in enumerate(molecule.nuclei):
            V_by_nucleus[A, mu, nu] = V_by_nucleus[A, nu, mu] = nuclear_attraction(
                a, b, nucleus.charge, nucleus.position_bohr)
        if progress is not None:
            now = monotonic()
            if now - last_report >= 5 or pair_index == len(pairs):
                progress(f"One-electron integrals: {pair_index:,}/{len(pairs):,} unique basis pairs; "
                         f"elapsed {now - started:.1f} s")
                last_report = now

    if progress is not None:
        progress(f"ERI evaluation: 0/{n_unique:,} unique ERIs (0.0%); reusing permutation symmetry.")
    completed = 0
    for pair_index, (mu, nu) in enumerate(pairs):
        for other_pair in range(pair_index + 1):
            lam, kap = pairs[other_pair]
            value = electron_repulsion(functions[mu], functions[nu], functions[lam], functions[kap])
            # (mu nu|lam kap): swap within either pair, or exchange the pairs.
            # Repeated indices may address the same entry; its value is identical.
            eri[mu, nu, lam, kap] = value
            eri[nu, mu, lam, kap] = value
            eri[mu, nu, kap, lam] = value
            eri[nu, mu, kap, lam] = value
            eri[lam, kap, mu, nu] = value
            eri[kap, lam, mu, nu] = value
            eri[lam, kap, nu, mu] = value
            eri[kap, lam, nu, mu] = value
            completed += 1
            if progress is not None:
                now = monotonic()
                if now - last_report >= 5 or completed == n_unique:
                    progress(f"ERI evaluation: {completed:,}/{n_unique:,} unique ERIs "
                             f"({100 * completed / n_unique:.1f}%), elapsed {now - started:.1f} s")
                    last_report = now

    V = V_by_nucleus.sum(axis=0)
    h = T + V
    for array in (S, T, V_by_nucleus, V, h, eri):
        array.setflags(write=False)
    return Integrals(S, T, V_by_nucleus, V, h, eri, molecule.nuclear_repulsion)
