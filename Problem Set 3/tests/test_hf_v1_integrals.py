"""Independent closed forms and center derivatives check the HW2 formulas."""

from dataclasses import replace
from math import erf, exp, pi, sqrt
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import hyp1f1

from hf_v1 import Center, Molecule, Nucleus, Occupations, PrimitiveGaussian, build_integrals
from hf_v1.integrals import (Gaussian, auxiliary_j, boys, electron_repulsion,
                           kinetic, nuclear_attraction, overlap, overlap_raw, resolve_basis)
from hf_v1.scf import density_matrices, fock_matrices, make_initial_guess, total_energy


def F0(T):
    return 1.0 if T == 0 else sqrt(pi / T) * erf(sqrt(T)) / 2


class IntegralTests(unittest.TestCase):
    def test_one_electron_triangles_match_full_evaluation(self):
        molecule = Molecule((Nucleus(1, (0.2, -0.4, 0.3)), Nucleus(2, (-0.6, 0.5, -0.2))))
        basis = (
            PrimitiveGaussian(0.7, Center.on_atom(0)),
            PrimitiveGaussian(0.4, Center.on_atom(1), (1, 0, 0)),
            PrimitiveGaussian(0.9, Center.fixed((0.5, 0.1, -0.2)), (0, 1, 1)),
            PrimitiveGaussian(0.3, Center.fixed((-0.2, -0.4, 0.2)), (2, 0, 0)),
        )
        functions = resolve_basis(molecule, basis)
        direct_S = np.array([[overlap(a, b) for b in functions] for a in functions])
        direct_T = np.array([[kinetic(a, b) for b in functions] for a in functions])
        direct_V = np.array([[[nuclear_attraction(a, b, nucleus.charge, nucleus.position_bohr)
                              for b in functions] for a in functions]
                            for nucleus in molecule.nuclei])
        with (patch('hf_v1.integrals.overlap', wraps=overlap) as s_call,
              patch('hf_v1.integrals.kinetic', wraps=kinetic) as t_call,
              patch('hf_v1.integrals.nuclear_attraction', wraps=nuclear_attraction) as v_call):
            integrals = build_integrals(molecule, basis)
        pairs = len(basis) * (len(basis) + 1) // 2
        self.assertEqual(s_call.call_count, pairs)
        self.assertEqual(t_call.call_count, pairs)
        self.assertEqual(v_call.call_count, len(molecule.nuclei) * pairs)
        for actual, expected in ((integrals.S, direct_S), (integrals.T, direct_T),
                                 (integrals.V_by_nucleus, direct_V)):
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(actual, actual.swapaxes(-1, -2))
            self.assertFalse(actual.flags.writeable)
        np.testing.assert_allclose(integrals.h, direct_T + direct_V.sum(axis=0), atol=1e-12)

    def test_unique_eri_assembly_matches_full_evaluation(self):
        molecule = Molecule((Nucleus(2, (0, 0, 0)),))
        basis = (
            PrimitiveGaussian(0.7, Center.fixed((0.2, -0.1, 0.3))),
            PrimitiveGaussian(0.4, Center.fixed((-0.3, 0.2, -0.1)), (1, 0, 0)),
            PrimitiveGaussian(0.9, Center.fixed((0.5, 0.1, -0.2)), (0, 1, 1)),
            PrimitiveGaussian(0.3, Center.fixed((-0.2, -0.4, 0.2)), (2, 0, 0)),
        )
        functions = resolve_basis(molecule, basis)
        M = len(basis)
        direct = np.empty((M, M, M, M))
        for index in np.ndindex(direct.shape):
            direct[index] = electron_repulsion(*(functions[i] for i in index))
        with patch('hf_v1.integrals.electron_repulsion', wraps=electron_repulsion) as evaluate:
            integrals = build_integrals(molecule, basis)
        pairs = M * (M + 1) // 2
        self.assertEqual(evaluate.call_count, pairs * (pairs + 1) // 2)
        np.testing.assert_allclose(integrals.eri, direct, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(integrals.eri, integrals.eri.transpose(1, 0, 2, 3))
        np.testing.assert_array_equal(integrals.eri, integrals.eri.transpose(0, 1, 3, 2))
        np.testing.assert_array_equal(integrals.eri, integrals.eri.transpose(2, 3, 0, 1))
        self.assertFalse(integrals.eri.flags.writeable)
        reference = replace(integrals, eri=direct)
        occupations = Occupations(1, 1)
        C = make_initial_guess(integrals, occupations, rotation=0.3)
        P = density_matrices(C, occupations)
        F = fock_matrices(integrals, P)
        F_reference = fock_matrices(reference, P)
        np.testing.assert_allclose(F, F_reference, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(total_energy(integrals, P, F),
                               total_energy(reference, P, F_reference), places=12)

    def setUp(self):
        self.a = Gaussian(0.7, (0, 0, 0), (0.2, -0.1, 0.3))
        self.b = Gaussian(0.4, (0, 0, 0), (-0.3, 0.2, -0.1))
        self.c = Gaussian(0.9, (0, 0, 0), (0.5, 0.1, -0.2))
        self.d = Gaussian(0.3, (0, 0, 0), (-0.2, -0.4, 0.2))

    def test_boys_zero_limit_and_hw2_recurrence(self):
        for T in (0.0, 1e-9, 0.1, 1.0, 10.0, 100.0):
            self.assertAlmostEqual(boys(0, T), F0(T), places=13)
            for n in range(7):
                self.assertAlmostEqual((2*n + 1)*boys(n, T),
                                       2*T*boys(n + 1, T) + exp(-T), places=12)
                self.assertAlmostEqual(boys(n, 0), 1/(2*n + 1), places=14)

    def test_same_center_s_closed_forms(self):
        a = Gaussian(0.6, (0, 0, 0), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(overlap(a, a), 1.0, places=13)
        self.assertAlmostEqual(kinetic(a, a), 3*a.exponent/2, places=13)
        self.assertAlmostEqual(nuclear_attraction(a, a, 2, a.center),
                               -4*sqrt(2*a.exponent/pi), places=13)
        self.assertAlmostEqual(electron_repulsion(a, a, a, a),
                               2*sqrt(a.exponent/pi), places=13)

    def test_boys_against_independent_special_function(self):
        # An independent reference, not the recurrence used by the implementation:
        # F_n(T) = 1F1(n+1/2; n+3/2; -T)/(2n+1).
        for n in (0, 1, 2, 4, 8, 16, 32, 100):
            for T in (1e-14, 1e-8, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0,
                      n+1-1e-8, n+1.0, n+1+1e-8):
                with self.subTest(n=n, T=T):
                    expected = hyp1f1(n+0.5, n+1.5, -T)/(2*n+1)
                    np.testing.assert_allclose(boys(n, T), expected, rtol=2e-13, atol=0)
        for n in (0, 1, 8, 32):
            expected = hyp1f1(n+0.5, n+1.5, -10000.0)/(2*n+1)
            np.testing.assert_allclose(boys(n, 10000.0), expected, rtol=2e-13, atol=0)

    def test_boys_invalid_arguments(self):
        for n, T in ((-1, 0), (0.5, 1), (float('nan'), 1), (float('inf'), 1),
                     (0, -1), (0, float('nan')), (0, float('inf'))):
            with self.subTest(n=n, T=T), self.assertRaises(ValueError):
                boys(n, T)

    def test_off_center_s_closed_forms(self):
        a, b, c, d = self.a, self.b, self.c, self.d
        A, B, C, D = [np.array(x.center) for x in (a, b, c, d)]
        p, q = a.exponent + b.exponent, c.exponent + d.exponent
        P = (a.exponent*A + b.exponent*B)/p
        Q = (c.exponent*C + d.exponent*D)/q
        mu = a.exponent*b.exponent/p
        AB2 = np.dot(A-B, A-B)
        kab = exp(-mu*AB2)
        kcd = exp(-c.exponent*d.exponent/q*np.dot(C-D, C-D))
        norm_ab = a.normalization*b.normalization
        S = norm_ab*kab*(pi/p)**1.5
        self.assertAlmostEqual(overlap(a, b), S, places=13)
        self.assertAlmostEqual(kinetic(a, b), mu*(3-2*mu*AB2)*S, places=13)
        self.assertAlmostEqual(nuclear_attraction(a, b, 3, C),
                               -3*norm_ab*kab*2*pi/p*F0(p*np.dot(P-C, P-C)), places=13)
        expected = (norm_ab*c.normalization*d.normalization*kab*kcd
                    * 2*pi**2.5/(p*q*sqrt(p+q))*F0(p*q/(p+q)*np.dot(P-Q, P-Q)))
        self.assertAlmostEqual(electron_repulsion(a, b, c, d), expected, places=13)

    def test_auxiliary_even_and_odd_moments_at_nucleus(self):
        p = 0.8
        center = (0.2, -0.3, 0.1)
        self.assertAlmostEqual(auxiliary_j((1, 0, 0), p, center, center), 0.0, places=14)
        self.assertAlmostEqual(auxiliary_j((2, 0, 0), p, center, center), 2*pi/(3*p*p), places=12)
        self.assertAlmostEqual(auxiliary_j((2, 2, 0), p, center, center), 4*pi/(15*p**3), places=12)

    def test_overlap_recurrence_from_hw2_1e(self):
        a = replace(self.a, powers=(1, 1, 0))
        b = replace(self.b, powers=(2, 0, 1))
        p = a.exponent + b.exponent
        P = (a.exponent*np.array(a.center) + b.exponent*np.array(b.center))/p
        rhs = ((P[0]-a.center[0])*overlap_raw(a, b)
               + a.powers[0]/(2*p)*overlap_raw(replace(a, powers=(0, 1, 0)), b)
               + b.powers[0]/(2*p)*overlap_raw(a, replace(b, powers=(1, 0, 1))))
        self.assertAlmostEqual(overlap_raw(replace(a, powers=(2, 1, 0)), b), rhs, places=13)

    def test_p_and_d_integrals_by_differentiating_s_centers(self):
        # Normalized p_x = (d/dA_x s)/sqrt(alpha).
        # Normalized d_xx = (d^2/dA_x^2 s + 2*alpha*s)/(alpha*sqrt(3)).
        a, b, c, d = self.a, self.b, self.c, self.d
        operations = {
            "overlap": lambda x: overlap(x, b),
            "kinetic": lambda x: kinetic(x, b),
            "attraction": lambda x: nuclear_attraction(x, b, 2, (0.1, 0.4, -0.2)),
            "repulsion": lambda x: electron_repulsion(x, b, c, d),
        }
        h = 3e-4
        plus = replace(a, center=(a.center[0]+h, *a.center[1:]))
        minus = replace(a, center=(a.center[0]-h, *a.center[1:]))
        for name, integral in operations.items():
            with self.subTest(integral=name):
                f_plus, f_zero, f_minus = integral(plus), integral(a), integral(minus)
                p_expected = (f_plus-f_minus)/(2*h*sqrt(a.exponent))
                d_expected = ((f_plus-2*f_zero+f_minus)/h**2 + 2*a.exponent*f_zero)/(a.exponent*sqrt(3))
                self.assertAlmostEqual(integral(replace(a, powers=(1, 0, 0))), p_expected, delta=2e-7)
                self.assertAlmostEqual(integral(replace(a, powers=(2, 0, 0))), d_expected, delta=3e-7)

    def test_eri_with_p_functions_on_both_electrons(self):
        a, b, c, d = self.a, self.b, self.c, self.d
        h = 3e-4
        mixed_derivative = 0.0
        for sign_a in (-1, 1):
            for sign_c in (-1, 1):
                ap = replace(a, center=(a.center[0]+sign_a*h, *a.center[1:]))
                cp = replace(c, center=(c.center[0]+sign_c*h, *c.center[1:]))
                mixed_derivative += sign_a*sign_c*electron_repulsion(ap, b, cp, d)
        expected = mixed_derivative/(4*h*h*sqrt(a.exponent*c.exponent))
        actual = electron_repulsion(replace(a, powers=(1, 0, 0)), b,
                                    replace(c, powers=(1, 0, 0)), d)
        self.assertAlmostEqual(actual, expected, delta=2e-7)

    def test_integral_symmetries_with_angular_momentum(self):
        a = replace(self.a, powers=(1, 0, 0))
        b, c, d = self.b, replace(self.c, powers=(0, 1, 1)), self.d
        self.assertAlmostEqual(overlap(a, c), overlap(c, a), places=13)
        self.assertAlmostEqual(kinetic(a, c), kinetic(c, a), places=13)
        expected = electron_repulsion(a, b, c, d)
        for quartet in ((b,a,c,d), (a,b,d,c), (b,a,d,c), (c,d,a,b),
                        (d,c,a,b), (c,d,b,a), (d,c,b,a)):
            self.assertAlmostEqual(electron_repulsion(*quartet), expected, places=12)

    def test_all_nuclei_contribute_and_centers_follow_geometry(self):
        mol = Molecule((Nucleus(1, (0, 0, -0.7)), Nucleus(2, (0, 0, 0.7))))
        basis = (PrimitiveGaussian(0.3, Center.on_atom(0)), PrimitiveGaussian(0.5, Center.on_atom(1)))
        ints = build_integrals(mol, basis)
        np.testing.assert_allclose(ints.V, ints.V_by_nucleus[0]+ints.V_by_nucleus[1])
        np.testing.assert_allclose(ints.h, ints.T+ints.V)
        self.assertAlmostEqual(ints.E_NN, 2/1.4)
        self.assertTrue(np.all(ints.V_by_nucleus[:, 0, 0] < 0))
        shift = np.array([0.2, 0.7, -0.4])
        translated = Molecule(tuple(Nucleus(x.charge, np.array(x.position_bohr)+shift) for x in mol.nuclei))
        translated_ints = build_integrals(translated, basis)
        for name in ("S", "T", "V", "eri"):
            np.testing.assert_allclose(getattr(ints, name), getattr(translated_ints, name), atol=1e-13)
        floating = PrimitiveGaussian(0.3, Center.fixed((0, 0, -0.7)))
        self.assertEqual(floating.center.resolve(translated), (0, 0, -0.7))
        moved = Molecule((mol.nuclei[0], Nucleus(2, (0, 0, 1.7))))
        self.assertNotAlmostEqual(build_integrals(moved, basis).S[0, 1], ints.S[0, 1])


if __name__ == "__main__":
    unittest.main()
