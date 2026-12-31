"""Run molecular-hydrogen calculations with the version-1 HF solver.

Default: separate triples of exponents for the s and p shells, shared
by all Cartesian components on both hydrogens (24 spatial basis functions).
The full calculation is slow with the explicit HW2 loops in version 1.
"""

import argparse

from hf_v1.handlers import (add_solver_arguments,
                             hydrogen_molecule, print_progress, report_results,
                             run_problem, settings_from_arguments)


def calculate_hydrogen(R, settings=None, rotations=(0.0, 0.3),
                       basis_name="sp", exponents=None, progress=None, *, rhf=False):
    """Return integrals and every SCF attempt; UHF unless rhf=True."""
    problem = hydrogen_molecule(R, basis_name, exponents)
    return run_problem(problem, rotations, settings, progress=progress, rhf=rhf)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_solver_arguments(parser, default_basis="sp", default_rotations=(0.0, 0.3))
    parser.add_argument("--distance", nargs="+", type=float, default=(1.4,),
                        help="H-H separations in bohr. Default: 1.4.")
    args = parser.parse_args(argv)
    try:
        settings = settings_from_arguments(args)
        problems = [hydrogen_molecule(R, args.basis, args.exponents) for R in args.distance]
        successful = True
        for R, problem in zip(args.distance, problems):
            print(f"\nH2 at R={R:g} bohr: building integrals for {problem.n_basis} functions...", flush=True)
            integrals, results = run_problem(problem, args.rotations, settings,
                                            progress=None if args.quiet else print_progress, rhf=args.rhf)
            converged = report_results(f"H2 ({'RHF' if args.rhf else 'UHF'}), R={R:g} bohr",
                                       problem, integrals, args.rotations, results)
            successful = successful and converged
        return 0 if successful else 1
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
