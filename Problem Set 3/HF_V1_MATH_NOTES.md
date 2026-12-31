# UHF mathematical notes and numerical examples

These notes retain the HW2 formula walkthrough and numerical examples.
For class responsibilities, attributes, methods, and program organization,
see [the software design document](HF_V1_DESIGN.md).

Keep three inputs separate: **nuclei**, **spatial Gaussian basis functions**,
and **molecular-orbital occupations**. The first two determine the integrals.
The occupations determine which columns of the evolving orbital coefficient
matrices contribute to each spin density.

The implementation follows the finite sums in
[HW2](../Problem%20Set%202/multi_electron_helium_homework.tex). It uses explicit
loops and a basic self-consistent-field iteration. All quantities are in
atomic units: positions in bohr, Gaussian exponents in bohr⁻², and energies
in hartree.

## 1. Physical inputs and computed quantities

| Object | What to supply | What it means |
| --- | --- | --- |
| `Nucleus` | `charge`, `position_bohr` | One nuclear charge and its three coordinates. |
| `Molecule` | A tuple of nuclei | The fixed nuclear geometry. |
| `PrimitiveGaussian` | `exponent`, `powers`, `center` | One normalized spatial basis ket. |
| `Center.on_atom(i)` | A zero-based nucleus index | The Gaussian follows nucleus `i` when the geometry changes. |
| `Center.fixed((x,y,z))` | Independent coordinates in bohr | A Gaussian center that need not coincide with any nucleus. |
| `Occupations` | `n_up`, `n_down`; optional occupied indices | Which molecular spin-orbitals to occupy. |
| `HFProblem` | Molecule, basis tuple, occupations | A convenient container for one calculation. |

Derive `n_nuclei` from `len(nuclei)` and `n_basis` from `len(basis)`. Also derive

$$
N=N_\uparrow+N_\downarrow,\qquad
Q_{\mathrm{mol}}=\sum_A Z_A-N,\qquad
M_S=\frac{N_\uparrow-N_\downarrow}{2}.
$$

This avoids storing several versions of the same count. Nuclear charge and
electron count are independent inputs, so ions work without a separate mode.
`Nucleus.from_angstrom(charge, position)` converts coordinates at the input
boundary; all subsequent calculations use bohr.

A basis function has Cartesian powers `(a_x,a_y,a_z)`: `(0,0,0)` is an
`s` primitive and `(1,0,0)` is `p_x`. Multiple primitives, including multiple
`s` primitives with different exponents, may share a center. They generally
overlap. Cartesian functions are not individually labeled by spherical
angular-momentum quantum numbers `l,m`.

**A Gaussian basis function has no electron count or spin occupation.** The
spatial molecular orbital kets are

$$
|\psi_p^\sigma\rangle=\sum_\mu C_{\mu p}^\sigma|\chi_\mu\rangle,
\qquad
|\varphi_{p\sigma}\rangle=|\psi_p^\sigma\rangle\otimes|\omega_\sigma\rangle.
$$

The two coefficient matrices are independent. Electrons can occupy molecular
orbitals spanning all centers; neither atomic electron counts nor local spin
populations are prescribed.

With `Occupations(n_up=2, n_down=1)`, fill the lowest two up-spin orbitals and
lowest down-spin orbital after each diagonalization. With a basis of at least
three functions, `Occupations(2, 1, up_indices=(0, 2), down_indices=(0,))`
instead prescribes an occupation pattern in the **energy-ordered** lists.
These indices are reapplied each iteration. They do not track orbital character
through crossings, and they do not select Gaussian primitives.

## 2. Files and the data flow

| File | Responsibility |
| --- | --- |
| [hf_v1/model.py](hf_v1/model.py) | Input records, units, center attachments, counts. |
| [hf_v1/integrals.py](hf_v1/integrals.py) | HW2 scalar integrals and matrix assembly. |
| [hf_v1/scf.py](hf_v1/scf.py) | Densities, Fock matrices, orbital updates, energy, convergence. |
| [molecular_hydrogen_hf_v1.py](molecular_hydrogen_hf_v1.py) | A complete two-center H₂ calculation. |
| [tests](tests/) | Closed-form, derivative, and many-electron checks. |

```mermaid
flowchart TD
    N["Nuclear charges and coordinates"] --> I["Resolve basis centers; build S, T, V, ERI"]
    B["Gaussian exponents, powers, and centers"] --> I
    N --> E["Nuclear repulsion E_NN"]
    I --> S["SCF: densities → Fock matrices → orbitals → densities"]
    O["Spin populations and occupation rule"] --> S
    C["Initial orbital coefficients"] --> S
    S --> R["Energy, orbitals, densities, convergence status"]
    E --> R
```

Use one explicit handoff between stages:

```python
from hf_v1 import (
    Center, HFProblem, Molecule, Nucleus, Occupations, PrimitiveGaussian,
    build_integrals, make_initial_guess, run_hf,
)

problem = HFProblem(
    molecule=Molecule(nuclei=(
        Nucleus(charge=1, position_bohr=(0.0, 0.0, -0.7)),
        Nucleus(charge=1, position_bohr=(0.0, 0.0, +0.7)),
    )),
    basis=tuple(
        PrimitiveGaussian(exponent=alpha, center=Center.on_atom(atom), powers=powers)
        for atom in (0, 1)
        for powers in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        for alpha in (0.30, 1.20, 4.80)
    ),
    occupations=Occupations(n_up=1, n_down=1),
)

integrals = build_integrals(problem.molecule, problem.basis)
C_initial = make_initial_guess(integrals, problem.occupations, rotation=0.3)
result = run_hf(integrals, problem.occupations,
                 initial_coefficients=C_initial)
print(result.converged, result.energy)
```

There is no need to pass the entire molecule into every mathematical helper.
`resolve_basis` first converts each center reference to a coordinate tuple.
An elementary integral then receives just the relevant Gaussian records and,
for nuclear attraction, one nuclear charge and position.

Let the number of basis functions be $M_b$ (named `M` in the Python assembly
and SCF routines). Arrays use the order of the supplied basis tuple:

| Array | Shape | Meaning |
| --- | --- | --- |
| `S[mu,nu]` | `(M_b,M_b)` | Spatial overlap. |
| `T[mu,nu]` | `(M_b,M_b)` | Kinetic energy. |
| `V_by_nucleus[A,mu,nu]` | `(n_nuclei,M_b,M_b)` | Attraction to nucleus `A` only. |
| `V[mu,nu]` | `(M_b,M_b)` | Sum of attractions to **all** nuclei. |
| `h[mu,nu]` | `(M_b,M_b)` | `T + V`. |
| `eri[mu,nu,lam,kap]` | `(M_b,M_b,M_b,M_b)` | Chemistry integral $(\mu\nu|\lambda\kappa)$. |
| `coefficients[spin,mu,p]` | `(2,M_b,M_b)` | Molecular orbital coefficients. |
| `densities[spin,mu,nu]` | `(2,M_b,M_b)` | Separate up/down densities. |
| `fock[spin,mu,nu]` | `(2,M_b,M_b)` | Separate up/down Fock matrices. |
| `occupations[spin,p]`, `orbital_energies[spin,p]` | `(2,M_b)` | Occupation numbers and orbital energies. |

Spin index `0` means up and `1` means down. `E_NN` is a scalar:

$$
E_{\mathrm{NN}}=\sum_{A<B}\frac{Z_AZ_B}{|\mathbf R_A-\mathbf R_B|}.
$$

Every Gaussian pair feels every nucleus, regardless of where the Gaussians
are centered. A floating Gaussian does not introduce a nuclear charge.
No spin indices are needed in the stored spatial integrals: the spin deltas
from HW2 are accounted for when forming Coulomb and exchange terms.

## 3. Implement HW2's matrix elements directly

### Gaussian products, overlaps, and kinetic energy: HW2 Problem 1

For a primitive with exponent $\alpha$, powers $\mathbf a$, and center
$\mathbf A$, use

$$
\langle\mathbf r|\chi_a\rangle
=N_{\mathbf a}(\alpha)\prod_j(r_j-A_j)^{a_j}e^{-\alpha|\mathbf r-\mathbf A|^2},
\qquad
N_{\mathbf a}(\alpha)=\left(\frac{2\alpha}{\pi}\right)^{3/4}
\sqrt{\frac{(4\alpha)^{a_x+a_y+a_z}}{\prod_j(2a_j-1)!!}},
$$

with $(-1)!!=1$. For a pair, compute

$$
p=\alpha+\beta,\qquad
\mathbf P=\frac{\alpha\mathbf A+\beta\mathbf B}{p},\qquad
\Delta_{AB}=\frac{\alpha\beta}{p}|\mathbf A-\mathbf B|^2.
$$

The one-dimensional polynomial coefficients are exactly those of HW2 1b:

$$
c_n^{(j)}=\sum_{i=\max(0,n-b_j)}^{\min(a_j,n)}
\binom{a_j}{i}\binom{b_j}{n-i}
(P_j-A_j)^{a_j-i}(P_j-B_j)^{b_j-n+i}.
$$

Write the Gaussian moment as

$$
I_n(p)=\begin{cases}
\Gamma((n+1)/2)p^{-(n+1)/2},&n\text{ even},\\
0,&n\text{ odd}.
\end{cases}
$$

`overlap_raw` evaluates the unnormalized overlap from 1c,

$$
S^{\mathrm{raw}}_{\mathbf a\mathbf b}
=e^{-\Delta_{AB}}\prod_j\sum_{n=0}^{a_j+b_j}c_n^{(j)}I_n(p).
$$

Multiply by $N_{\mathbf a}N_{\mathbf b}$ only at the end. The overlap
recurrence derived in 1e gives the same result and is checked independently
in the tests. `kinetic` implements the second-derivative result of 1f–g:

$$
T_{ab}=N_{\mathbf a}N_{\mathbf b}\left[
\beta(2L_b+3)S^{\mathrm{raw}}_{\mathbf a\mathbf b}
-2\beta^2\sum_jS^{\mathrm{raw}}_{\mathbf a,\mathbf b+2\mathbf e_j}
-\frac12\sum_jb_j(b_j-1)S^{\mathrm{raw}}_{\mathbf a,\mathbf b-2\mathbf e_j}
\right],\qquad L_b=b_x+b_y+b_z.
$$

Skip lowering terms with zero coefficient. In particular, **do not normalize
the shifted primitives separately**; all these terms carry the original
$N_{\mathbf a}N_{\mathbf b}$.

### Nuclear attraction and Boys functions: HW2 Problems 2 and 4

For one nucleus $(Z,\mathbf C)$,

$$
V^{(\mathbf C)}_{ab}=-Z N_{\mathbf a}N_{\mathbf b}e^{-\Delta_{AB}}
\sum_{\mathbf n=\mathbf0}^{\mathbf a+\mathbf b}c_{\mathbf n}
J_{\mathbf n}(p,\mathbf P,\mathbf C),\qquad
c_{\mathbf n}=\prod_jc_{n_j}^{(j)}.
$$

`auxiliary_j` uses the substitution from 2d,
$t=s/\sqrt{p+s^2}$, and the finite Boys-function sum from 2e. To make every
factor explicit, define

$$
\widetilde D_{\mathbf n,\mathbf m}
=\prod_j\binom{n_j}{2m_j}\frac{(2m_j-1)!!}{(2p)^{m_j}}
(C_j-P_j)^{n_j-2m_j}.
$$

Then

$$
J_{\mathbf n}=\frac{2\pi}{p}
\sum_{\mathbf m=\mathbf0}^{\lfloor\mathbf n/2\rfloor}
\widetilde D_{\mathbf n,\mathbf m}
\sum_{k=0}^{M}(-1)^k\binom{M}{k}
F_{N-2M+k}(p|\mathbf P-\mathbf C|^2),
$$

where $N=n_x+n_y+n_z$, $M=m_x+m_y+m_z$, and the bound means
$0\le m_j\le\lfloor n_j/2\rfloor$ separately for $j=x,y,z$.
This $M$ is the sum of the moment indices, not the basis dimension $M_b$.
The function `boys` evaluates HW2's defining one-dimensional integral

$$
F_n(T)=\int_0^1t^{2n}e^{-Tt^2}\,dt
$$

using the recurrence derived in HW2 Problem 4, with the exact value
$F_n(0)=1/(2n+1)$ at zero argument. For $T\ge n+1$, start from

$$
F_0(T)=\frac{\sqrt\pi}{2\sqrt T}\operatorname{erf}(\sqrt T)
$$

and apply the upward recurrence

$$
F_{k+1}(T)=\frac{(2k+1)F_k(T)-e^{-T}}{2T}.
$$

For smaller arguments, avoid subtraction of nearly equal numbers by using
the downward recurrence. With $G_k(T)=e^T F_k(T)$, it becomes

$$
G_k(T)=\frac{2T G_{k+1}(T)+1}{2k+1}.
$$

Start at an order $m>n$ with $G_m=0$, and use the bound
$G_m\le 1/(2m+1-2T)$ when $m>T-1/2$. This follows from
$1-t^2\le-2\log t$ in the defining integral for $G_m$.
At each downward step, the omitted-tail bound is multiplied by
$2T/(2k+1)$. Increase the starting order until the propagated bound at $n$
is below $10^{-16}$ times the computed value, then return $e^{-T}G_n$.
This controls the truncation error separately from floating-point roundoff.
No numerical quadrature is used in the integral implementation.

**Coefficient convention in HW2 2e.** The current assignment reuses the
symbol $D$ after the even-power reindexing. It cannot be the unchanged
coefficient from 2c: that earlier coefficient contains the binomial and
Gaussian-moment factors, while the displacement factors are still outside
it. Explicitly, for the even indices,

$$
\widetilde D_{\mathbf n,\mathbf m}
=\frac{D^{(2c)}_{\mathbf n,2\mathbf m}}{\pi^{3/2}p^M}
\prod_j(C_j-P_j)^{n_j-2m_j}.
$$

The code's local `D` is the fully specified $\widetilde D$ above. This makes
the result consistent with the defining integral in 2b and the substitution
in 2d. For example,
$J_{(1,0,0)}=(2\pi/p)(C_x-P_x)F_1(p|\mathbf P-\mathbf C|^2)$.

### Electron repulsion: HW2 Problem 3

Store **chemistry order** throughout:

$$
(ab|cd)=\langle\chi_a\chi_c|r_{12}^{-1}|\chi_b\chi_d\rangle.
$$

Thus `a,b` share $\mathbf r_1$ and `c,d` share $\mathbf r_2$. Construct
$(p,\mathbf P,c^{AB})$ and $(q,\mathbf Q,c^{CD})$ independently. Then

$$
(ab|cd)=N_{\mathbf a}N_{\mathbf b}N_{\mathbf c}N_{\mathbf d}
e^{-\Delta_{AB}-\Delta_{CD}}
\sum_{\mathbf n=\mathbf0}^{\mathbf a+\mathbf b}
\sum_{\boldsymbol\ell=\mathbf0}^{\mathbf c+\mathbf d}
c_{\mathbf n}^{AB}c_{\boldsymbol\ell}^{CD}K_{\mathbf n,\boldsymbol\ell}.
$$

`auxiliary_k` implements the change of variables in 3b–c, with
$\rho=pq/(p+q)$ and $\boldsymbol\Delta=\mathbf P-\mathbf Q$:

$$
K_{\mathbf n,\boldsymbol\ell}
=\sum_{\mathbf k=\mathbf0}^{\mathbf n+\boldsymbol\ell}
B_{\mathbf n,\boldsymbol\ell,\mathbf k}
J_{\mathbf k}(\rho,\boldsymbol\Delta,\mathbf0),
\qquad
B_{\mathbf n,\boldsymbol\ell,\mathbf k}
=\prod_j A_{n_j,\ell_j,k_j}I_{n_j+\ell_j-k_j}(p+q),
$$

$$
A_{n,\ell,k}
=\sum_{i=\max(0,k-\ell)}^{\min(n,k)}
\binom ni\binom\ell{k-i}
\left(\frac q{p+q}\right)^i
\left(-\frac p{p+q}\right)^{k-i}.
$$

All vector bounds are componentwise. The repulsion code calls the very same
`auxiliary_j` used for attraction. It does not introduce a different ERI
formalism or numerically integrate over two electron positions.

## 4. From Slater–Condon to a self-consistent calculation

Use HW2's diagonal determinant rule with $\hat f=\hat h$ and
$\hat g=r_{12}^{-1}$. The spatial basis can overlap; the occupied molecular
spin-orbitals used in the determinant must be orthonormal. Impose

$$
(C^\sigma)^TSC^\sigma=\mathbf1,\qquad
P_{\mu\nu}^\sigma=\sum_p n_{p\sigma}C_{\mu p}^\sigma C_{\nu p}^\sigma,
\qquad P=P^\uparrow+P^\downarrow.
$$

The electron count is $\operatorname{Tr}(P^\sigma S)$, not
$\operatorname{Tr}(P^\sigma)$. Up/down spatial orbitals need not be mutually
orthogonal because their spin kets already are.

The determinant energy becomes

$$
E_{\mathrm{el}}=\sum_{\mu\nu}P_{\mu\nu}h_{\mu\nu}
+\frac12\sum_{\mu\nu\lambda\kappa}
P_{\mu\nu}P_{\lambda\kappa}(\mu\nu|\lambda\kappa)
-\frac12\sum_\sigma\sum_{\mu\nu\lambda\kappa}
P_{\mu\nu}^\sigma P_{\lambda\kappa}^\sigma(\mu\lambda|\nu\kappa).
$$

Varying the orbitals subject to orthonormality gives the UHF equations

$$
F^\sigma C^\sigma=SC^\sigma\varepsilon^\sigma,\qquad
F_{\mu\nu}^\sigma=h_{\mu\nu}
+\sum_{\lambda\kappa}P_{\lambda\kappa}(\mu\nu|\lambda\kappa)
-\sum_{\lambda\kappa}P_{\lambda\kappa}^\sigma(\mu\lambda|\nu\kappa).
$$

These are direct loops in `fock_matrices`. The exchange term reads
`eri[mu, lam, nu, kap]`, whereas Coulomb reads
`eri[mu, nu, lam, kap]`. The spin deltas in HW2 explain why exchange includes
only the same-spin density. No additional spin multiplicity factor belongs
in these formulas.

For $S=U s U^T$, form $X=U s^{-1/2}U^T$ and diagonalize
$X^TF^\sigma X$. If its eigenvectors are $\widetilde C^\sigma$, then
$C^\sigma=X\widetilde C^\sigma$. The assignment assumes an independent
basis; the code reports an error if the smallest overlap eigenvalue is at
most $10^{-10}$ times the largest.

With `rhf=True`, the solver imposes $C^\uparrow=C^\downarrow$ and
identical occupied orbital indices. Thus $P^\uparrow=P^\downarrow=P/2$,
where $P$ is the total density, and the shared Fock matrix is

$$
F_{\mu\nu}=h_{\mu\nu}
+\sum_{\lambda\kappa}P_{\lambda\kappa}
\left[(\mu\nu|\lambda\kappa)-\frac12(\mu\lambda|\nu\kappa)\right].
$$

Only one Fock matrix is built and diagonalized per iteration. The total
energy reduces to $E_{\mathrm{NN}}+\tfrac12\sum_{\mu\nu}
P_{\mu\nu}(h_{\mu\nu}+F_{\mu\nu})$. Both spin slots are retained in
returned arrays. The default `rhf=False` leaves the spin orbitals independent.

`run_hf` follows these steps (with one shared orbital problem in RHF):

1. `initialize_coefficients`: make initial $S$-orthonormal orbitals, or accept supplied coefficients.
   The default diagonalizes $h$. An optional occupied–unoccupied rotation
   in opposite directions for the two spins creates a spatially asymmetric guess.
2. `density_matrices`: form both densities with the specified occupations.
3. `fock_matrices`: build $F^\uparrow$ and $F^\downarrow$ from the input densities.
4. `update_orbitals`: solve the orbital eigenproblems; `density_matrices` applies the occupation rule.
5. Form new orbital densities and rebuild their Fock matrices. Evaluate
   energy with `total_energy` using these matching quantities.
6. `iteration_diagnostics` measures changes and the residual, and
   `has_converged` checks all tolerances. If necessary, `mix_densities`
   prepares the next input.
7. `build_scf_result` collects the final state and calls
   `orbital_energy_expectations` to report the orbital energies.

The reported total energy is

$$
E_{\mathrm{tot}}=E_{\mathrm{NN}}
+\frac12\sum_{\sigma\mu\nu}P_{\mu\nu}^\sigma
\big(h_{\mu\nu}+F_{\mu\nu}^\sigma\big).
$$

This includes nuclear repulsion once and removes the electron–electron
double counting in the sum of occupied orbital energies.

Default convergence requires all three conditions: absolute energy change
below $10^{-10}$ hartree, largest absolute density-entry change below
$10^{-8}$, and largest absolute entry of
$F^\sigma P^\sigma S-SP^\sigma F^\sigma$ below $10^{-8}$. The default
maximum is 200 iterations. `history` contains these quantities for each step;
`converged=False` explicitly reports an exhausted iteration limit.

Optional `SCFSettings(damping=0.3)` feeds
$0.7P_{\mathrm{new}}+0.3P_{\mathrm{input}}$ into the next Fock build.
The default damping is zero. Reported densities always come from the
reported occupied orbitals, even if the intermediate input density was
mixed. The returned energy and Fock matrices are rebuilt from that same
orbital density. Returned orbital energies are the diagonal entries of
$(C^\sigma)^TF^\sigma C^\sigma$: they are orbital expectation values if
the calculation has not converged.

Fixing $N_\uparrow,N_\downarrow$ fixes $M_S$, not necessarily total spin.
The result also reports

$$
\langle\hat{\mathbf S}^2\rangle
=M_S^2+\frac N2
-\sum_{i\in\mathrm{occ}\uparrow}\sum_{j\in\mathrm{occ}\downarrow}
\left| (C_i^\uparrow)^T S C_j^\downarrow\right|^2.
$$

## 5. Running and checking the implementation

Use the NumPy/SciPy environment from Problem Set 1, or install the packages
listed in [requirements.txt](requirements.txt). From the repository root:

```bash
conda activate gto-hydrogen
cd "Problem Set 3"
python molecular_hydrogen_hf_v1.py
python molecular_hydrogen_hf_v1.py --basis sp --distance 1.4
python -m unittest discover -s tests -v
```

The default H₂ calculation includes complete Cartesian `s` and `p`
shells on each proton. Each shell has its own prescribed exponent triple,
shared by all its Cartesian components on both atoms:

| Shell | Exponents (bohr⁻²) |
| --- | --- |
| `s` | 0.30, 1.20, 4.80 |
| `p` | 0.40, 1.60, 6.40 |
| `d` (optional extension) | 0.50, 2.00, 8.00 |

Each component uses three independent primitives. Choose the shells with `--basis`:

| Option | Functions on each H | Total spatial basis functions |
| --- | --- | --- |
| `--basis s` | Three radial primitives for `s` | 6 |
| `--basis sp` (default) | Three each for `s`, `p_x`, `p_y`, `p_z` | 24 |
| `--basis spd` (optional) | Three each for the above plus `d_xx`, `d_yy`, `d_zz`, `d_xy`, `d_xz`, `d_yz` | 60 |

Each primitive is a separate column of the spatial basis. SCF varies its
coefficient independently; there are no prescribed contraction coefficients.
Thus the default matrix dimension is $24\times24$. The `sp` ERI array contains
$24^4=331{,}776$ entries, but only 45,150 unique ERIs are evaluated
with the direct HW2 sums. Swapping indices within either pair and exchanging
the two pairs supplies all equivalent entries without new integral evaluations.

Use `--exponents` to override the shell-specific defaults with one shared
radial set, without optimizing it:

```bash
python molecular_hydrogen_hf_v1.py --basis sp --exponents 0.30 1.20 4.80
python molecular_hydrogen_hf_v1.py --basis s --exponents 0.30
```

The second command reproduces the original two-function example. Keeping
`--exponents 0.30` with `--basis sp` or `spd` gives the earlier 8- or
20-function calculations, respectively.

The six Cartesian quadratic functions span five angular `d` combinations
and an additional `s`-symmetry radial combination proportional to
$(x^2+y^2+z^2)e^{-\alpha r^2}$ in coordinates relative to each center.
Both atoms always receive complete shells. The up/down occupations remain
one electron each; adding basis functions gives the occupied molecular
orbitals more freedom to change shape.

These are illustrative, nested primitive bases with prescribed exponents,
not fitted standard basis sets. The `spd` option takes longer because the
HW2 loops evaluate the symmetry-unique quartets and fill the full four-index array. Use `--distance`
to select one or more separations. The default is $1.4$ bohr, a fixed test
geometry rather than the result of a bond-length optimization. The notebook
performs the scan and minimization.

The following earlier diagnostic results use the smaller **24-function `sp` basis**,
with exponents $0.30$, $1.20$, and $4.80$ bohr⁻²:

| Separation (bohr) | Initial rotation (radians) | Converged total energy (hartree) | $\langle\hat{\mathbf S}^2\rangle$ |
| --- | --- | --- | --- |
| 1.4 | 0 | −1.1122033691 | approximately 0 |
| 1.4 | 0.3 | −1.1122033691 | approximately 0 |
| 6.0 | 0 | −0.7057888023 | approximately 0 |
| 6.0 | 0.3 | −0.9570911273 | 0.999640 |

At the same fixed separation of $1.4$ bohr, the earlier one-exponent `sp`
basis (`--exponents 0.30`, 8 functions) gives $-0.9553359143$ hartree.
Adding the two more compact primitives per angular function lowers the
energy to $-1.1122033691$ hartree. All these total energies include nuclear
repulsion; the comparison changes only the available basis functions.

The stretched example illustrates why a converged symmetric solution need
not be the lowest UHF solution. The assignment compares initial guesses
within the single-determinant UHF ansatz. These diagnostic values are not
results for the currently assigned shell-specific exponents.

Tests check analytic `s` integrals, off-center `p` and `d` integrals using
center derivatives, the HW2 overlap recurrence, ERI symmetries, and translation
invariance. They also check single-Gaussian hydrogen and helium, a
three-electron SCF calculation, one-electron self-interaction cancellation,
the closed-shell limit, prescribed occupations, and equality with an explicit
occupied-orbital Slater–Condon sum. A deliberately unfinished damped run
checks that failure still returns a consistent orbital density and energy.
The expanded-basis check verifies complete shells on both centers, convergence
with `s` and `p` functions, and energy lowering relative to the original `s` basis.
The radial-basis check verifies each shell’s triple across all its Cartesian components,
the 6/24/60 basis sizes, and a usable overlap matrix for each at $R=1.4$ bohr.

For a bond-length scan, make a new `Molecule` for each separation, resolve
the attached basis centers, rebuild the integrals, and run SCF. For different
occupations or initial guesses at the **same geometry and basis**, pass the
same integrals to `run_hf`. Changing nuclear charges, coordinates, Gaussian
centers, powers, or exponents requires rebuilding the integral data.

This first version is intended for small bases of real Cartesian Gaussian
primitives. It stores the full ERI array and evaluates the HW2 sums directly
for each symmetry-unique quartet; terms with exactly zero coefficients are
skipped, without a numerical cutoff. Reusing real-orbital permutation symmetry
reduces integral work without changing the Fock sums or introducing screening.


The helium section of the [HW3 notebook](hf_v1.ipynb) uses three independent s primitives
at a charge-2 nucleus. It optimizes their positive exponents through
logarithmic variables, rebuilding the integrals and converging SCF at every
trial. There is no nuclear repulsion for this one-nucleus system. The
H₂ section of the same notebook instead fixes the exponents and
varies the nuclear separation, minimizing electronic energy **plus** `1/R`.


Overlap, kinetic, and per-nucleus attraction matrices are real symmetric.
Assembly evaluates only pairs with `mu >= nu` and mirrors each value. For
24 functions, this reduces the pair evaluations for each matrix from 576
to 300 without changing the scalar HW2 formulas or applying parity-based skips.
