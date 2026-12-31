"""Check the application boundaries used by the HW3 notebook."""

from dataclasses import replace
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np

from helium_hf_v1 import calculate_helium, helium_energy
from molecular_hydrogen_hf_v1 import calculate_hydrogen
from hf_v1 import Occupations, SCFSettings
from hf_v1 import handlers


class HandlerTests(unittest.TestCase):
    def test_rhf_keyword_reaches_species_solvers(self):
        _, attempts = calculate_hydrogen(1.4, basis_name='s', exponents=(0.3,), rhf=True)
        self.assertTrue(all(r.converged for r in attempts))
        for result in attempts:
            np.testing.assert_array_equal(result.coefficients[0], result.coefficients[1])
        _, helium = calculate_helium(rhf=True)
        self.assertTrue(helium[0].converged)
        self.assertAlmostEqual(helium_energy(handlers.DEFAULT_EXPONENTS, rhf=True), helium[0].energy)
        self.assertAlmostEqual(helium[0].spin_squared, 0, places=12)

    def test_rhf_rejects_triplet_before_building_integrals(self):
        problem = replace(handlers.hydrogen_molecule(1.4), occupations=Occupations(2, 0))
        with patch.object(handlers, 'build_integrals') as build:
            with self.assertRaisesRegex(ValueError, 'closed shell'):
                handlers.run_problem(problem, rhf=True)
        build.assert_not_called()

    def test_progress_reports_work_without_changing_results(self):
        problem = handlers.hydrogen_molecule(1.4, 's', (0.3,))
        output = StringIO()
        with redirect_stdout(output):
            quiet_integrals, quiet_results = handlers.run_problem(problem, (0, 0.3))
        self.assertEqual(output.getvalue(), '')
        messages = []
        live_integrals, live_results = handlers.run_problem(problem, (0, 0.3), progress=messages.append)
        np.testing.assert_array_equal(live_integrals.eri, quiet_integrals.eri)
        for live, quiet in zip(live_results, quiet_results):
            self.assertEqual(live.energy, quiet.energy)
            self.assertEqual(live.history, quiet.history)
            np.testing.assert_array_equal(live.densities, quiet.densities)
        self.assertTrue(any('6/6 unique ERIs (100.0%)' in message for message in messages))
        self.assertTrue(any('Initial guess 2/2' in message for message in messages))
        iteration_messages = [m for m in messages if m.startswith('SCF ') and 'max|dP|=' in m]
        self.assertEqual(len(iteration_messages), sum(len(r.history) for r in live_results))
        self.assertTrue(all('residual=' in m and 'elapsed' in m for m in iteration_messages))
        self.assertIn('Converged.', messages[-1])
        messages.clear()
        _, failed = handlers.run_problem(problem, (0.3,), SCFSettings(max_iterations=1),
                                         progress=messages.append)
        self.assertFalse(failed[0].converged)
        self.assertIn('without convergence', messages[-1])

    def test_integral_progress_updates_before_completion(self):
        problem = handlers.hydrogen_molecule(1.4, 's', (0.3,))
        messages = []
        # Simulate elapsed time without slowing down the integral calculation.
        with patch('hf_v1.integrals.monotonic', side_effect=range(0, 60, 6)):
            handlers.build_integrals(problem.molecule, problem.basis, progress=messages.append)
        self.assertIn('starting', messages[0])
        self.assertTrue(any('1/6 unique ERIs (16.7%)' in message for message in messages))
        self.assertIn('6/6 unique ERIs (100.0%)', messages[-1])

    def test_helium_uses_three_centered_s_functions_and_no_nuclear_repulsion(self):
        problem = handlers.helium_atom()
        self.assertEqual(problem.n_basis, 3)
        self.assertEqual(problem.molecule.total_nuclear_charge, 2)
        self.assertEqual((problem.occupations.n_up, problem.occupations.n_down), (1, 1))
        for primitive in problem.basis:
            self.assertEqual(primitive.powers, (0, 0, 0))
            self.assertEqual(primitive.center.resolve(problem.molecule), (0, 0, 0))
        integrals, attempts = calculate_helium()
        result = handlers.lowest_converged(attempts)
        self.assertEqual(integrals.E_NN, 0)
        self.assertEqual(result.energy, result.electronic_energy)
        single_primitive_energies = [2 * integrals.h[i, i] + integrals.eri[i, i, i, i]
                                     for i in range(3)]
        self.assertLess(result.energy, min(single_primitive_energies))
        for P in result.densities:
            self.assertAlmostEqual(np.trace(P @ integrals.S), 1, places=10)

    def test_helium_objective_rejects_invalid_and_unconverged_trials(self):
        for exponents in ((0.3, 1.2), (0.3, 0.3, 4.8), (0, 1.2, 4.8),
                          (0.3, float('nan'), 4.8)):
            with self.subTest(exponents=exponents), self.assertRaises(ValueError):
                helium_energy(exponents)
        with self.assertRaises(RuntimeError):
            helium_energy(handlers.DEFAULT_EXPONENTS, SCFSettings(max_iterations=1))

    def test_helium_energy_is_invariant_under_exponent_permutation(self):
        original = helium_energy((0.3, 1.2, 4.8))
        permuted = helium_energy((4.8, 0.3, 1.2))
        self.assertAlmostEqual(original, permuted, places=11)

    def test_default_hydrogen_basis_moves_with_both_atoms(self):
        for R in (1.4, 6.0):
            problem = handlers.hydrogen_molecule(R)
            self.assertEqual(problem.n_basis, 24)
            self.assertAlmostEqual(problem.molecule.nuclear_repulsion, 1 / R)
            for atom in (0, 1):
                functions = [p for p in problem.basis if p.center.atom_index == atom]
                self.assertEqual(len(functions), 12)
                self.assertTrue(all(sum(p.powers) <= 1 for p in functions))
                for shell in 'sp':
                    for powers in handlers.SHELL_POWERS[shell]:
                        self.assertEqual(sorted(p.exponent for p in functions if p.powers == powers),
                                         list(handlers.DEFAULT_H2_EXPONENTS[shell]))
                for primitive in functions:
                    self.assertEqual(primitive.center.resolve(problem.molecule),
                                     (0, 0, (-1 if atom == 0 else 1) * R / 2))
        for R in (0, -1, float('inf'), float('nan')):
            with self.subTest(R=R), self.assertRaises(ValueError):
                handlers.hydrogen_molecule(R)

    def test_shell_exponents_and_shared_override(self):
        exponents = {'s': (0.2, 0.8), 'p': (0.4,)}
        problem = handlers.hydrogen_molecule(1.4, 'sp', exponents)
        self.assertEqual(problem.n_basis, 10)
        for primitive in problem.basis:
            shell = 'sp'[sum(primitive.powers)]
            self.assertIn(primitive.exponent, exponents[shell])
        shared = handlers.hydrogen_molecule(1.4, 'sp', (0.3,))
        self.assertEqual(shared.n_basis, 8)
        self.assertTrue(all(p.exponent == 0.3 for p in shared.basis))
        for invalid in ({'s': (0.3,)}, {'s': (0.3,), 'p': ()},
                        {'s': (0.3,), 'p': (0.4, 0.4)},
                        {'s': (0.3,), 'p': (-1,)},
                        {'s': (0.3,), 'p': (float('nan'),)}):
            with self.subTest(exponents=invalid), self.assertRaises(ValueError):
                handlers.hydrogen_molecule(1.4, 'sp', invalid)

    def test_multiple_guesses_share_one_integral_build_and_select_lowest(self):
        problem = handlers.hydrogen_molecule(6, 's', (0.3,))
        with patch.object(handlers, 'build_integrals', wraps=handlers.build_integrals) as build:
            integrals, attempts = handlers.run_problem(problem, (0, 0.3))
        self.assertEqual(build.call_count, 1)
        self.assertTrue(all(r.converged for r in attempts))
        best = handlers.lowest_converged(attempts)
        self.assertIs(best, attempts[1])
        self.assertLess(best.energy, attempts[0].energy - 0.1)
        self.assertAlmostEqual(best.electronic_energy + integrals.E_NN, best.energy)
        failed = replace(best, converged=False, energy=best.energy - 1)
        nonfinite = replace(best, energy=float('-inf'))
        self.assertIs(handlers.lowest_converged((failed, nonfinite, best)), best)
        for results in ((), (failed,), (nonfinite,)):
            with self.assertRaises(RuntimeError):
                handlers.lowest_converged(results)

    def test_rotational_constant_units_and_inverse_square_scaling(self):
        # Independent SI evaluation of h / (8*pi^2*c*I), with c in cm/s.
        R = 1.4
        I = (1837.15 * 9.1093837e-31 / 2) * (R * 5.29177210903e-11)**2
        expected = 6.62607015e-34 / (8 * np.pi**2 * 2.99792458e10 * I)
        self.assertAlmostEqual(handlers.rotational_constant(R), expected, places=5)
        self.assertAlmostEqual(handlers.rotational_constant(2*R), expected / 4, places=5)
        for R, mass in ((0, 1837.15), (1.4, -1), (float('nan'), 1837.15)):
            with self.assertRaises(ValueError):
                handlers.rotational_constant(R, mass)


if __name__ == '__main__':
    unittest.main()
