"""Species setup and shared reporting for the hf_v1 problem drivers.

Handlers build inputs and call the solver; the HW2 integral and SCF algorithms
remain in integrals.py and scf.py. All positions and exponents use atomic units.
"""

from collections.abc import Mapping
from math import isfinite

import numpy as np

from .model import Center, HFProblem, Molecule, Nucleus, Occupations, PrimitiveGaussian
from .integrals import build_integrals
from .scf import SCFSettings, make_initial_guess, run_hf, validate_rhf_occupations


DEFAULT_EXPONENTS = (0.30, 1.20, 4.80)
DEFAULT_H2_EXPONENTS = {
    "s": (0.30, 1.20, 4.80),
    "p": (0.40, 1.60, 6.40),
    "d": (0.50, 2.00, 8.00),
}
SHELL_POWERS = {
    "s": ((0, 0, 0),),
    "p": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "d": ((2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)),
}


def atomic_basis(molecule, basis_name="sp", exponents=DEFAULT_EXPONENTS):
    """Place complete Cartesian shells on each atom.

    exponents is a shell-to-exponents mapping or one sequence shared by all
    shells. Every Cartesian component of a shell uses the same radial set.

    Args:
        molecule (Molecule): Nuclear charges and coordinates in bohr.
        basis_name (str): Shell selection: "s", "sp", or "spd".
        exponents (Mapping[str, Sequence[float]] | Sequence[float]): Positive, finite,
            distinct exponents in bohr^-2, specified per shell or shared across shells.

    Returns:
        tuple[PrimitiveGaussian, ...]: Primitives ordered by atom, shell, Cartesian
            powers, and exponent.

    Raises:
        ValueError: If the shell selection is invalid or any shell has missing,
            repeated, nonpositive, or nonfinite exponents.
    """
    if basis_name not in ("s", "sp", "spd"):
        raise ValueError("basis_name must be s, sp, or spd.")
    if isinstance(exponents, Mapping):
        if any(shell not in exponents for shell in basis_name):
            raise ValueError("Supply exponents for every requested shell.")
        radial_sets = {shell: tuple(float(a) for a in exponents[shell]) for shell in basis_name}
    else:
        shared = tuple(float(a) for a in exponents)
        radial_sets = {shell: shared for shell in basis_name}
    for values in radial_sets.values():
        if (not values or len(set(values)) != len(values)
                or any(not isfinite(a) or a <= 0 for a in values)):
            raise ValueError("Exponents within each shell must be nonempty, positive, finite, and distinct.")
    return tuple(
        PrimitiveGaussian(exponent=alpha, center=Center.on_atom(atom), powers=powers)
        for atom in range(molecule.n_nuclei)
        for shell in basis_name
        for powers in SHELL_POWERS[shell]
        for alpha in radial_sets[shell]
    )


def hydrogen_molecule(R, basis_name="sp", exponents=None):
    """H2 at z = +/-R/2, using the prescribed s/p radial sets by default.

    Args:
        R (float): Positive, finite internuclear separation in bohr.
        basis_name (str): Shell selection: "s", "sp", or "spd".
        exponents (Mapping[str, Sequence[float]] | Sequence[float] | None): Positive,
            finite, distinct exponents in bohr^-2, specified per shell or shared across
            shells. None uses DEFAULT_H2_EXPONENTS.

    Returns:
        HFProblem: Two hydrogen nuclei and basis functions with Occupations(1, 1).

    Raises:
        ValueError: If R is nonpositive or nonfinite, or the basis specification is
            invalid.
    """
    if not isfinite(R) or R <= 0:
        raise ValueError("The H-H separation must be positive and finite.")
    molecule = Molecule((Nucleus(1, (0, 0, -R / 2)), Nucleus(1, (0, 0, R / 2))))
    if exponents is None:
        exponents = DEFAULT_H2_EXPONENTS
    return HFProblem(molecule, atomic_basis(molecule, basis_name, exponents), Occupations(1, 1))


def helium_atom(basis_name="s", exponents=DEFAULT_EXPONENTS):
    """Neutral helium: Z=2 at the origin, with one up and one down electron.

    Args:
        basis_name (str): Shell selection: "s", "sp", or "spd".
        exponents (Mapping[str, Sequence[float]] | Sequence[float]): Positive, finite,
            distinct exponents in bohr^-2, specified per shell or shared across shells.

    Returns:
        HFProblem: Helium nucleus and basis functions with Occupations(1, 1).

    Raises:
        ValueError: If the basis specification is invalid.
    """
    molecule = Molecule((Nucleus(2, (0, 0, 0)),))
    return HFProblem(molecule, atomic_basis(molecule, basis_name, exponents), Occupations(1, 1))


def print_progress(message):
    """Flush each update immediately in a notebook or terminal.

    Args:
        message (str): Progress message to print immediately.
    """
    print(message, flush=True)


def run_problem(problem, rotations=(0.0,), settings=None, progress=None, *, rhf=False):
    """Build integrals once and return (integrals, results) for all guesses.

    Results follow the order of rotations. Nonconverged attempts remain in
    the results so callers can report them instead of silently dropping them.
    Supply progress=print_progress for live integral and SCF updates, or any
    callable accepting a message string. The default is silent.
    Set rhf=True for closed-shell RHF; both spins then share each rotation.

    Args:
        problem (HFProblem): Nuclear geometry, Gaussian basis, and spin occupations.
        rotations (Sequence[float]): Initial-guess rotation angles in radians.
        settings (SCFSettings | None): Iteration controls. None uses the default
            settings.
        progress (Callable[[str], None] | None): Optional progress callback. Defaults to
            None for silent execution.
        rhf (bool): Whether to enforce closed-shell RHF. Defaults to False for UHF.

    Returns:
        tuple[Integrals, tuple[SCFResult, ...]]: One integral container and the SCF
            attempts in rotation order.

    Raises:
        ValueError: If rotations are empty or nonfinite, or the basis or occupations are
            invalid.
    """
    rotations = tuple(rotations)
    if not rotations or any(not isfinite(angle) for angle in rotations):
        raise ValueError("Supply at least one finite initial-guess rotation.")
    if rhf:
        validate_rhf_occupations(problem.occupations, problem.n_basis)
    integrals = build_integrals(problem.molecule, problem.basis, progress=progress)
    results = []
    for guess, angle in enumerate(rotations, start=1):
        if progress is not None:
            progress(f"Initial guess {guess}/{len(rotations)}: rotation={angle:g} rad")
        C = make_initial_guess(integrals, problem.occupations, rotation=angle, rhf=rhf)
        results.append(run_hf(integrals, problem.occupations, settings, C, progress=progress, rhf=rhf))
    return integrals, tuple(results)


def lowest_converged(results):
    """Select the lowest finite converged HF attempt, or report failure.

    Args:
        results (Sequence[SCFResult]): SCF attempts, including any nonconverged results.

    Returns:
        SCFResult: Lowest-energy finite converged attempt.

    Raises:
        RuntimeError: If no attempt has a finite converged energy.
    """
    candidates = [r for r in results if r.converged and isfinite(r.energy)]
    if not candidates:
        raise RuntimeError("No initial guess produced a finite converged SCF result.")
    return min(candidates, key=lambda r: r.energy)


def rotational_constant(R, hydrogen_mass=1837.15):
    """Rigid-rotor B_e in cm^-1 for two H masses separated by R bohr.

    Uses atomic masses in electron masses and E_h/(hc) = 219474.63 cm^-1.
    This is also the equilibrium-distance approximation B_0 approximately B_e.

    Args:
        R (float): Positive, finite internuclear separation in bohr.
        hydrogen_mass (float): Positive, finite atomic mass in electron masses. Defaults
            to 1837.15.

    Returns:
        float: Equilibrium rigid-rotor constant in cm^-1.

    Raises:
        ValueError: If separation or mass is nonpositive or nonfinite.
    """
    if not isfinite(R) or R <= 0 or not isfinite(hydrogen_mass) or hydrogen_mass <= 0:
        raise ValueError("Separation and hydrogen mass must be positive and finite.")
    reduced_mass = hydrogen_mass / 2
    moment_of_inertia = reduced_mass * R**2
    return 219474.63 / (2 * moment_of_inertia)


def add_solver_arguments(parser, default_basis, default_rotations):
    """Common CLI inputs; each species driver supplies its own defaults.

    Args:
        parser (argparse.ArgumentParser): Parser to which solver options are added in
            place.
        default_basis (str): Default angular-shell selection for the species runner.
        default_rotations (Sequence[float]): Default initial-guess angles in radians.
    """
    parser.add_argument("--basis", choices=("s", "sp", "spd"), default=default_basis,
                        help=f"Angular shells on each atom. Default: {default_basis}.")
    parser.add_argument("--exponents", nargs="+", type=float, default=None,
                        help="Override the prescribed shell-specific exponents with one shared radial set (bohr^-2).")
    parser.add_argument("--rotations", nargs="+", type=float, default=default_rotations,
                        help="Initial occupied/virtual orbital rotation angles in radians.")
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument("--rhf", action="store_true", help="Use closed-shell RHF; default: UHF.")
    parser.add_argument("--quiet", action="store_true", help="Hide integral and SCF progress updates.")
    parser.add_argument("--damping", type=float, default=0.0,
                        help="Fraction of previous input density retained, 0 <= value < 1.")


def settings_from_arguments(args):
    """Construct solver settings from parsed command-line options.

    Args:
        args (argparse.Namespace): Parsed arguments containing max_iterations and
            damping.

    Returns:
        SCFSettings: Validated iteration settings.

    Raises:
        ValueError: If the iteration limit or damping is invalid.
    """
    return SCFSettings(max_iterations=args.max_iterations, damping=args.damping)


def report_results(label, problem, integrals, rotations, results):
    """Print complete energy/convergence information; return whether all converged.

    Args:
        label (str): Species or geometry label for the printed report.
        problem (HFProblem): Nuclear geometry, Gaussian basis, and spin occupations.
        integrals (Integrals): Fixed matrix elements and nuclear repulsion for this
            geometry and basis.
        rotations (Sequence[float]): Initial-guess rotation angles in radians.
        results (Sequence[SCFResult]): SCF attempts, including any nonconverged results.

    Returns:
        bool: Whether every supplied attempt converged.
    """
    print(f"{label}: {problem.molecule.n_nuclei} nuclei, {problem.n_basis} spatial functions, "
          f"charge={problem.molecular_charge}")
    print(f"S, T, V shapes: {integrals.S.shape}; ERI shape: {integrals.eri.shape}")
    print(f"Nuclear repulsion: {integrals.E_NN:.10f} hartree")
    for angle, result in zip(rotations, results):
        counts = [np.trace(P @ integrals.S) for P in result.densities]
        print(f"  rotation={angle:g}: E_total={result.energy:.10f}, "
              f"E_electronic={result.electronic_energy:.10f}, <S^2>={result.spin_squared:.6f}")
        print(f"    N_up={counts[0]:.6f}, N_down={counts[1]:.6f}; {result.message} "
              f"Iterations: {len(result.history)}; residual: {result.history[-1].residual:.2e}")
    return all(result.converged for result in results)
