"""Run a helium HF calculation with exactly three s-type Gaussian primitives.

Use helium_energy(exponents) as the objective inside an outer optimization
of the three positive exponents. Each evaluation rebuilds the integrals and
converges the electronic orbitals with hf_v1.
"""

import argparse

from hf_v1.handlers import (DEFAULT_EXPONENTS, helium_atom, lowest_converged,
                             print_progress, report_results, run_problem)
from hf_v1 import SCFSettings


def calculate_helium(exponents=DEFAULT_EXPONENTS, settings=None, progress=None, *, rhf=False):
    """Return integrals and SCF attempts; UHF unless rhf=True."""
    exponents = tuple(exponents)
    if len(exponents) != 3:
        raise ValueError("The helium problem requires exactly three s-type exponents.")
    problem = helium_atom(basis_name="s", exponents=exponents)
    return run_problem(problem, rotations=(0.0,), settings=settings, progress=progress, rhf=rhf)


def helium_energy(exponents, settings=None, progress=None, *, rhf=False):
    """Outer-optimization objective: converged HF energy for three exponents.

    Invalid or nearly dependent bases raise ValueError; an unconverged SCF
    raises RuntimeError. Callers must handle these failures explicitly.
    """
    _, results = calculate_helium(exponents, settings, progress=progress, rhf=rhf)
    return lowest_converged(results).energy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exponents", nargs=3, type=float, default=DEFAULT_EXPONENTS,
                        help="Three trial exponents in bohr^-2; default: 0.30 1.20 4.80.")
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument("--rhf", action="store_true", help="Use closed-shell RHF; default: UHF.")
    parser.add_argument("--quiet", action="store_true", help="Hide integral and SCF progress updates.")
    parser.add_argument("--damping", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        settings = SCFSettings(max_iterations=args.max_iterations, damping=args.damping)
        print(f"Helium trial exponents: {args.exponents}", flush=True)
        integrals, results = calculate_helium(args.exponents, settings,
                                            progress=None if args.quiet else print_progress, rhf=args.rhf)
        problem = helium_atom(basis_name="s", exponents=args.exponents)
        return 0 if report_results(f"He ({'RHF' if args.rhf else 'UHF'})", problem, integrals, (0.0,), results) else 1
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
