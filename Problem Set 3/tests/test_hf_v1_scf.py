"""Check particle counts, Slater--Condon energies, and actual SCF solutions."""

from math import pi, sqrt
import unittest
from unittest.mock import patch

import numpy as np

from hf_v1.handlers import DEFAULT_H2_EXPONENTS, hydrogen_molecule
from hf_v1 import (Center, HFProblem, Molecule, Nucleus, Occupations, PrimitiveGaussian,
                 SCFSettings, build_integrals, make_initial_guess, run_hf)
from hf_v1.scf import (density_matrices, fock_matrices, occupation_numbers,
                     orthogonalizer, residuals, total_energy, solve_orbitals)


def atom(charge, exponents, occupations):
    return HFProblem(Molecule((Nucleus(charge, (0, 0, 0)),)),
                     tuple(PrimitiveGaussian(a, Center.on_atom(0)) for a in exponents), occupations)


class SCFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h2 = hydrogen_molecule(1.4, basis_name="s", exponents=(0.30,))
        cls.ints = build_integrals(cls.h2.molecule, cls.h2.basis)

    def assert_consistent(self, integrals, occupations, result):
        S, P, C, F = integrals.S, result.densities, result.coefficients, result.fock
        for s, count in enumerate((occupations.n_up, occupations.n_down)):
            np.testing.assert_allclose(C[s].T @ S @ C[s], np.eye(len(S)), atol=1e-12)
            self.assertAlmostEqual(np.trace(P[s] @ S), count, places=12)
            np.testing.assert_allclose(P[s] @ S @ P[s], P[s], atol=1e-12)
        np.testing.assert_allclose(density_matrices(C, occupations), P, atol=1e-13)
        np.testing.assert_allclose(fock_matrices(integrals, P), F, atol=1e-13)
        self.assertAlmostEqual(total_energy(integrals, P, F), result.energy, places=13)
        self.assertAlmostEqual(result.electronic_energy + integrals.E_NN, result.energy, places=13)

    def test_hydrogen_energy_and_one_electron_self_interaction(self):
        problem = atom(1, (8/(9*pi),), Occupations(1, 0))
        ints = build_integrals(problem.molecule, problem.basis)
        result = run_hf(ints, problem.occupations)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.energy, -4/(3*pi), places=13)
        self.assertAlmostEqual(result.spin_squared, 0.75, places=13)
        self.assert_consistent(ints, problem.occupations, result)
        # Cancellation also holds for an arbitrary orbital in a larger basis,
        # even before it has been made self-consistent.
        occ = Occupations(1, 0)
        C = make_initial_guess(self.ints, occ, rotation=0.31)
        P = density_matrices(C, occ)
        F = fock_matrices(self.ints, P)
        self.assertAlmostEqual(total_energy(self.ints, P, F),
                               np.sum(P[0]*self.ints.h) + self.ints.E_NN, places=13)

    def test_single_gaussian_helium(self):
        alpha = (4*sqrt(2)-1)**2/(9*pi)
        problem = atom(2, (alpha,), Occupations(1, 1))
        ints = build_integrals(problem.molecule, problem.basis)
        result = run_hf(ints, problem.occupations)
        self.assertTrue(result.converged)
        expected = 3*alpha - 8*sqrt(2*alpha/pi) + 2*sqrt(alpha/pi)
        self.assertAlmostEqual(result.energy, expected, places=12)
        self.assertAlmostEqual(result.spin_squared, 0.0, places=13)
        self.assert_consistent(ints, problem.occupations, result)

    def test_density_energy_matches_occupied_orbital_slater_condon_sum(self):
        problem = atom(3, (0.2, 0.7, 2.0), Occupations(2, 1))
        ints = build_integrals(problem.molecule, problem.basis)
        C = make_initial_guess(ints, problem.occupations, rotation=0.31)
        occupied = [(s, C[s][:, i]) for s in (0, 1)
                    for i in problem.occupations.indices(s, problem.n_basis)]
        expected = ints.E_NN + sum(c @ ints.h @ c for s, c in occupied)
        for spin_i, ci in occupied:
            for spin_j, cj in occupied:
                # (ii|jj) - delta_spin (ij|ji), in the occupied MO basis.
                J = np.einsum("a,b,c,d,abcd", ci, ci, cj, cj, ints.eri)
                K = np.einsum("a,b,c,d,abcd", ci, cj, cj, ci, ints.eri)
                expected += 0.5*(J - (spin_i == spin_j)*K)
        P = density_matrices(C, problem.occupations)
        actual = total_energy(ints, P, fock_matrices(ints, P))
        self.assertAlmostEqual(actual, expected, places=12)

    def test_h2_closed_shell_limit(self):
        result = run_hf(self.ints, self.h2.occupations)
        self.assertTrue(result.converged)
        g = np.ones(2)/sqrt(2*(1+self.ints.S[0, 1]))
        expected = (2*g @ self.ints.h @ g
                    + np.einsum("a,b,c,d,abcd", g, g, g, g, self.ints.eri) + self.ints.E_NN)
        self.assertAlmostEqual(result.energy, expected, places=12)
        self.assertAlmostEqual(result.spin_squared, 0.0, places=12)
        np.testing.assert_allclose(result.densities[0], result.densities[1], atol=1e-13)
        self.assert_consistent(self.ints, self.h2.occupations, result)

    def test_stretched_h2_spin_asymmetric_solution(self):
        problem = hydrogen_molecule(6.0, basis_name="s", exponents=(0.30,))
        ints = build_integrals(problem.molecule, problem.basis)
        symmetric = run_hf(ints, problem.occupations)
        C = make_initial_guess(ints, problem.occupations, rotation=0.3)
        broken = run_hf(ints, problem.occupations, initial_coefficients=C)
        self.assertTrue(symmetric.converged and broken.converged)
        self.assertLess(broken.energy, symmetric.energy - 0.1)
        self.assertGreater(broken.spin_squared, 0.99)
        self.assertLess(broken.spin_squared, 1.0)
        self.assertLess(np.max(np.abs(residuals(ints.S, broken.densities, broken.fock))), 1e-8)
        self.assert_consistent(ints, problem.occupations, broken)

    def test_rhf_fock_and_energy_follow_closed_shell_formula(self):
        problem = atom(4, (0.2, 0.7, 2.0), Occupations(2, 2))
        ints = build_integrals(problem.molecule, problem.basis)
        C = make_initial_guess(ints, problem.occupations, rotation=0.31, rhf=True)
        np.testing.assert_array_equal(C[0], C[1])
        P = density_matrices(C, problem.occupations)
        total = P.sum(axis=0)
        expected = (ints.h + np.einsum('lk,mnlk->mn', total, ints.eri)
                    - 0.5 * np.einsum('lk,mlnk->mn', total, ints.eri))
        F = fock_matrices(ints, P, rhf=True)
        for spin in (0, 1):
            np.testing.assert_allclose(F[spin], expected, atol=1e-13)
        self.assertAlmostEqual(total_energy(ints, P, F),
                               ints.E_NN + 0.5 * np.sum(total * (ints.h + expected)), places=12)

    def test_rhf_keeps_shared_orbitals_and_uses_one_diagonalization(self):
        C = make_initial_guess(self.ints, self.h2.occupations, rotation=0.3, rhf=True)
        with patch('hf_v1.scf.solve_orbitals', wraps=solve_orbitals) as solve:
            result = run_hf(self.ints, self.h2.occupations, SCFSettings(damping=0.3), C, rhf=True)
        self.assertTrue(result.converged)
        self.assertEqual(solve.call_count, len(result.history))
        for array in (result.coefficients, result.densities, result.fock, result.orbital_energies):
            np.testing.assert_array_equal(array[0], array[1])
        self.assertAlmostEqual(result.spin_squared, 0, places=12)
        self.assertAlmostEqual(result.energy, run_hf(self.ints, self.h2.occupations).energy, places=10)
        self.assert_consistent(self.ints, self.h2.occupations, result)

    def test_rhf_stretched_hydrogen_stays_above_unrestricted_solution(self):
        problem = hydrogen_molecule(6, 's', (0.3,))
        ints = build_integrals(problem.molecule, problem.basis)
        restricted = run_hf(ints, problem.occupations, rhf=True)
        C = make_initial_guess(ints, problem.occupations, rotation=0.3)
        unrestricted = run_hf(ints, problem.occupations, initial_coefficients=C)
        self.assertTrue(restricted.converged and unrestricted.converged)
        self.assertLess(unrestricted.energy, restricted.energy - 0.1)
        self.assertAlmostEqual(restricted.spin_squared, 0, places=12)
        self.assertGreater(unrestricted.spin_squared, 0.99)

    def test_rhf_rejects_unpaired_occupations_and_spin_broken_guess(self):
        for occ in (Occupations(2, 0), Occupations(1, 0),
                    Occupations(1, 1, up_indices=(0,), down_indices=(1,))):
            with self.subTest(occupations=occ), self.assertRaisesRegex(ValueError, 'closed shell'):
                run_hf(self.ints, occ, rhf=True)
        C = make_initial_guess(self.ints, self.h2.occupations, rotation=0.3)
        with self.assertRaisesRegex(ValueError, 'identical initial spin coefficients'):
            run_hf(self.ints, self.h2.occupations, initial_coefficients=C, rhf=True)
        with self.assertRaisesRegex(ValueError, 'identical spin densities'):
            fock_matrices(self.ints, density_matrices(C, self.h2.occupations), rhf=True)

    def test_three_electron_scf_and_reversed_spin_populations(self):
        problem = atom(3, (0.2, 1.5), Occupations(2, 1))
        ints = build_integrals(problem.molecule, problem.basis)
        up = run_hf(ints, problem.occupations)
        down = run_hf(ints, Occupations(1, 2))
        self.assertTrue(up.converged and down.converged)
        self.assertAlmostEqual(up.energy, down.energy, places=12)
        self.assertAlmostEqual(up.spin_squared, 0.75, places=12)
        self.assert_consistent(ints, problem.occupations, up)
        self.assert_consistent(ints, Occupations(1, 2), down)

    def test_fixed_occupation_indices(self):
        occ = Occupations(1, 0, up_indices=(1,))
        np.testing.assert_array_equal(occupation_numbers(occ, 2), [[0, 1], [0, 0]])
        result = run_hf(self.ints, occ)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.energy,
                               result.coefficients[0, :, 1] @ self.ints.h @ result.coefficients[0, :, 1]
                               + self.ints.E_NN, places=12)
        self.assert_consistent(self.ints, occ, result)

    def test_damped_iteration_and_failure_return_consistent_state(self):
        C = make_initial_guess(self.ints, self.h2.occupations, rotation=0.3)
        failed = run_hf(self.ints, self.h2.occupations, SCFSettings(max_iterations=1, damping=0.3), C)
        self.assertFalse(failed.converged)
        self.assertIn("without convergence", failed.message)
        self.assert_consistent(self.ints, self.h2.occupations, failed)
        result = run_hf(self.ints, self.h2.occupations, SCFSettings(damping=0.3), C)
        self.assertTrue(result.converged)
        self.assert_consistent(self.ints, self.h2.occupations, result)
        for s in (0, 1):
            np.testing.assert_allclose(result.fock[s] @ result.coefficients[s],
                                       self.ints.S @ result.coefficients[s] * result.orbital_energies[s],
                                       atol=3e-8, rtol=0)

    def test_expanded_h2_basis(self):
        problem = hydrogen_molecule(1.4, basis_name="sp", exponents=(0.30,))
        self.assertEqual(problem.n_basis, 8)
        for atom_index in (0, 1):
            powers = {b.powers for b in problem.basis if b.center.atom_index == atom_index}
            self.assertEqual(powers, {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)})
        ints = build_integrals(problem.molecule, problem.basis)
        result = run_hf(ints, problem.occupations)
        self.assertTrue(result.converged)
        self.assert_consistent(ints, problem.occupations, result)
        self.assertLess(result.energy, run_hf(self.ints, self.h2.occupations).energy)
        expanded = hydrogen_molecule(1.4, basis_name="spd", exponents=(0.30,))
        self.assertEqual(expanded.n_basis, 20)
        for atom_index in (0, 1):
            d_powers = {b.powers for b in expanded.basis
                        if b.center.atom_index == atom_index and sum(b.powers) == 2}
            self.assertEqual(d_powers, {(2,0,0), (0,2,0), (0,0,2), (1,1,0), (1,0,1), (0,1,1)})

    def test_three_radial_primitives_per_angular_function(self):
        from hf_v1.integrals import overlap, resolve_basis
        for shells, count in (("s", 6), ("sp", 24), ("spd", 60)):
            problem = hydrogen_molecule(1.4, basis_name=shells)
            self.assertEqual(problem.n_basis, count)
            groups = {}
            for primitive in problem.basis:
                key = (primitive.center.atom_index, primitive.powers)
                groups.setdefault(key, []).append(primitive.exponent)
            for (_, powers), exponents in groups.items():
                self.assertEqual(tuple(exponents), DEFAULT_H2_EXPONENTS["spd"[sum(powers)]])
            functions = resolve_basis(problem.molecule, problem.basis)
            S = np.array([[overlap(a, b) for b in functions] for a in functions])
            X = orthogonalizer(S)
            np.testing.assert_allclose(X.T @ S @ X, np.eye(count), atol=1e-9, rtol=0)
        with self.assertRaises(ValueError):
            hydrogen_molecule(1.4, exponents=())
        with self.assertRaises(ValueError):
            hydrogen_molecule(1.4, exponents=(0.30, 0.30))

    def test_invalid_counts_centers_and_linearly_dependent_basis(self):
        with self.assertRaises(ValueError):
            atom(1, (0.3,), Occupations(2, 0))
        with self.assertRaises(ValueError):
            Occupations(2, 0, up_indices=(0, 0))
        with self.assertRaises(ValueError):
            Center()
        with self.assertRaises(ValueError):
            Center.on_atom(3).resolve(self.h2.molecule)
        with self.assertRaises(ValueError):
            PrimitiveGaussian(-0.3, Center.on_atom(0))
        with self.assertRaises(ValueError):
            orthogonalizer(np.ones((2, 2)))
        with self.assertRaises(ValueError):
            run_hf(self.ints, self.h2.occupations, initial_coefficients=np.ones((2, 2, 2)))


if __name__ == "__main__":
    unittest.main()
