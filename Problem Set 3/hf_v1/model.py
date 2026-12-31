"""Immutable physical inputs. Lengths are bohr; Gaussian exponents are bohr^-2."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Integral

BOHR_TO_ANGSTROM = 0.529177210903
Vector3 = tuple[float, float, float]
Powers = tuple[int, int, int]


def _vector3(value, name: str) -> Vector3:
    """Validate and convert a three-component coordinate vector.

    Args:
        value (Sequence[float]): Three coordinate components.
        name (str): Field name used in validation errors.

    Returns:
        Vector3: Three finite coordinates converted to floats.

    Raises:
        ValueError: If there are not exactly three finite numeric values.
    """
    result = tuple(float(x) for x in value)
    if len(result) != 3 or not all(isfinite(x) for x in result):
        raise ValueError(f"{name} must contain three finite numbers.")
    return result


def _integer(value, name: str, minimum: int = 0) -> int:
    """Validate an integer field without accepting booleans.

    Args:
        value (int): Value to validate.
        name (str): Field name used in validation errors.
        minimum (int): Smallest permitted integer. Defaults to 0.

    Returns:
        int: Validated integer.

    Raises:
        ValueError: If value is a boolean, is not integral, or is smaller than minimum.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


@dataclass(frozen=True)
class Nucleus:
    """A fixed atomic nucleus.

    Attributes:
        charge (int): Positive nuclear charge in units of the proton charge.
        position_bohr (Vector3): Cartesian nuclear coordinates in bohr.
    """
    charge: int
    position_bohr: Vector3

    def __post_init__(self):
        """Validate and normalize the stored fields.

        Raises:
            ValueError: Charge is not a positive integer or coordinates are invalid.
        """
        object.__setattr__(self, "charge", _integer(self.charge, "charge", 1))
        object.__setattr__(self, "position_bohr", _vector3(self.position_bohr, "position_bohr"))

    @classmethod
    def from_angstrom(cls, charge: int, position) -> Nucleus:
        """Construct a nucleus from coordinates in angstrom.

        Args:
            charge (int): Positive nuclear charge in units of the proton charge.
            position (Sequence[float]): Three Cartesian coordinates in angstrom.

        Returns:
            Nucleus: Nucleus with coordinates converted to bohr.

        Raises:
            ValueError: If the charge or coordinates are invalid.
        """
        return cls(charge, tuple(x / BOHR_TO_ANGSTROM for x in _vector3(position, "position")))


@dataclass(frozen=True)
class Molecule:
    """A collection of distinct fixed nuclei.

    Attributes:
        nuclei (tuple[Nucleus, ...]): Nonempty sequence of nuclei with distinct
            coordinates.
    """
    nuclei: tuple[Nucleus, ...]

    def __post_init__(self):
        """Validate and normalize the stored fields.

        Raises:
            ValueError: Nuclei are missing, have the wrong type, or occupy coincident
                coordinates.
        """
        nuclei = tuple(self.nuclei)
        if not nuclei or not all(isinstance(atom, Nucleus) for atom in nuclei):
            raise ValueError("nuclei must be a nonempty sequence of Nucleus objects.")
        if len({atom.position_bohr for atom in nuclei}) != len(nuclei):
            raise ValueError("Distinct nuclei cannot have coincident coordinates.")
        object.__setattr__(self, "nuclei", nuclei)

    @property
    def n_nuclei(self) -> int:
        """Count the nuclei in the molecule.

        Returns:
            int: Number of nuclei.
        """
        return len(self.nuclei)

    @property
    def total_nuclear_charge(self) -> int:
        """Sum all nuclear charges.

        Returns:
            int: Sum of the nuclear charges.
        """
        return sum(atom.charge for atom in self.nuclei)

    @property
    def nuclear_repulsion(self) -> float:
        """Evaluate the pairwise nuclear repulsion energy.

        Returns:
            float: Sum of Z_A Z_B / R_AB over nuclear pairs, in hartree.
        """
        energy = 0.0
        for i, a in enumerate(self.nuclei):
            for b in self.nuclei[:i]:
                distance = sqrt(sum((x - y) ** 2 for x, y in zip(a.position_bohr, b.position_bohr)))
                energy += a.charge * b.charge / distance
        return energy


@dataclass(frozen=True)
class Center:
    """A basis center attached to an atom or fixed in space.

    Exactly one location field must be supplied.

    Attributes:
        atom_index (int | None): Zero-based nuclear index, or None for a fixed center.
        position_bohr (Vector3 | None): Fixed coordinates in bohr, or None for an
            attached center.
    """

    atom_index: int | None = None
    position_bohr: Vector3 | None = None

    def __post_init__(self):
        """Validate and normalize the stored fields.

        Raises:
            ValueError: Both or neither location fields are supplied, or the selected
                location is invalid.
        """
        if (self.atom_index is None) == (self.position_bohr is None):
            raise ValueError("Specify exactly one of atom_index and position_bohr.")
        if self.atom_index is not None:
            object.__setattr__(self, "atom_index", _integer(self.atom_index, "atom_index"))
        else:
            object.__setattr__(self, "position_bohr", _vector3(self.position_bohr, "position_bohr"))

    @classmethod
    def on_atom(cls, index: int) -> Center:
        """Attach a basis center to a nucleus.

        Args:
            index (int): Zero-based index of the attached nucleus.

        Returns:
            Center: Center attached to the selected nucleus.

        Raises:
            ValueError: If index is not a nonnegative integer.
        """
        return cls(atom_index=index)

    @classmethod
    def fixed(cls, position_bohr) -> Center:
        """Create an independent basis center.

        Args:
            position_bohr (Sequence[float]): Three finite Cartesian coordinates in bohr.

        Returns:
            Center: Center fixed at the supplied coordinates.

        Raises:
            ValueError: If coordinates do not contain three finite values.
        """
        return cls(position_bohr=position_bohr)

    def resolve(self, molecule: Molecule) -> Vector3:
        """Resolve this center for the supplied molecular geometry.

        Args:
            molecule (Molecule): Nuclear charges and coordinates in bohr.

        Returns:
            Vector3: Resolved Cartesian coordinates in bohr.

        Raises:
            ValueError: If the attached nucleus does not exist.
        """
        if self.atom_index is None:
            return self.position_bohr
        if self.atom_index >= molecule.n_nuclei:
            raise ValueError(f"Basis center refers to missing atom {self.atom_index}.")
        return molecule.nuclei[self.atom_index].position_bohr


@dataclass(frozen=True)
class PrimitiveGaussian:
    """A normalized Cartesian basis primitive.

    Attributes:
        exponent (float): Positive finite Gaussian exponent in bohr^-2.
        center (Center): Atom attachment or fixed position.
        powers (Powers): Nonnegative Cartesian powers (a_x, a_y, a_z). Defaults to (0,
            0, 0).
    """

    exponent: float
    center: Center
    powers: Powers = (0, 0, 0)

    def __post_init__(self):
        """Validate and normalize the stored fields.

        Raises:
            ValueError: The exponent, center, or Cartesian powers are invalid.
        """
        exponent = float(self.exponent)
        if not isfinite(exponent) or exponent <= 0:
            raise ValueError("Gaussian exponents must be positive and finite.")
        if not isinstance(self.center, Center):
            raise ValueError("center must be a Center object.")
        powers = tuple(_integer(x, "Cartesian power") for x in self.powers)
        if len(powers) != 3:
            raise ValueError("powers must contain three nonnegative integers.")
        object.__setattr__(self, "exponent", exponent)
        object.__setattr__(self, "powers", powers)


@dataclass(frozen=True)
class Occupations:
    """Molecular spin-orbital occupations, independent of the Gaussian basis.

    Explicit indices refer to the energy-ordered orbitals at each diagonalization;
    they do not track orbital character through crossings.

    Attributes:
        n_up (int): Nonnegative number of up-spin electrons.
        n_down (int): Nonnegative number of down-spin electrons.
        up_indices (tuple[int, ...] | None): Explicit up-spin orbital indices; None
            fills the lowest n_up orbitals.
        down_indices (tuple[int, ...] | None): Explicit down-spin orbital indices; None
            fills the lowest n_down orbitals.
    """

    n_up: int
    n_down: int
    up_indices: tuple[int, ...] | None = None
    down_indices: tuple[int, ...] | None = None

    def __post_init__(self):
        """Validate and normalize the stored fields.

        Raises:
            ValueError: Counts or explicit indices are invalid, repeated, or inconsistent.
        """
        for spin in ("up", "down"):
            count = _integer(getattr(self, f"n_{spin}"), f"n_{spin}")
            object.__setattr__(self, f"n_{spin}", count)
            field = f"{spin}_indices"
            indices = getattr(self, field)
            if indices is not None:
                indices = tuple(_integer(i, field) for i in indices)
                if len(indices) != count or len(set(indices)) != len(indices):
                    raise ValueError(f"{field} must contain exactly {count} distinct indices.")
                object.__setattr__(self, field, tuple(sorted(indices)))

    @property
    def n_electrons(self) -> int:
        """Count the electrons in both spin sectors.

        Returns:
            int: Total number of occupied spin orbitals.
        """
        return self.n_up + self.n_down

    @property
    def m_s(self) -> float:
        """Calculate the determinant spin projection.

        Returns:
            float: Spin projection (n_up - n_down) / 2, in units of hbar.
        """
        return (self.n_up - self.n_down) / 2

    def indices(self, spin: int, rank: int) -> tuple[int, ...]:
        """Select and validate occupied orbital indices for one spin sector.

        Args:
            spin (int): Spin sector: 0 for up or 1 for down.
            rank (int): Number of available spatial orbitals.

        Returns:
            tuple[int, ...]: Occupied zero-based orbital indices in this spin sector.

        Raises:
            ValueError: If spin is not 0 or 1, or occupations exceed the available rank.
        """
        if spin not in (0, 1):
            raise ValueError("spin must be 0 (up) or 1 (down).")
        count = (self.n_up, self.n_down)[spin]
        prescribed = (self.up_indices, self.down_indices)[spin]
        indices = tuple(range(count)) if prescribed is None else prescribed
        if count > rank or any(i >= rank for i in indices):
            raise ValueError(f"Spin sector {spin} cannot fit its occupations into rank {rank}.")
        return indices


@dataclass(frozen=True)
class HFProblem:
    """Physical inputs for one Hartree-Fock calculation.

    Attributes:
        molecule (Molecule): Nuclear charges and coordinates in bohr.
        basis (tuple[PrimitiveGaussian, ...]): Ordered, nonempty spatial basis.
        occupations (Occupations): Occupied molecular-orbital indices for each spin.
    """
    molecule: Molecule
    basis: tuple[PrimitiveGaussian, ...]
    occupations: Occupations

    def __post_init__(self):
        """Validate and normalize the stored fields.

        Raises:
            ValueError: The basis is empty or invalid, a center is unresolved, or
                occupations exceed the basis size.
        """
        basis = tuple(self.basis)
        if not basis or not all(isinstance(x, PrimitiveGaussian) for x in basis):
            raise ValueError("basis must be a nonempty sequence of PrimitiveGaussian objects.")
        for primitive in basis:
            primitive.center.resolve(self.molecule)
        for spin in (0, 1):
            self.occupations.indices(spin, len(basis))
        object.__setattr__(self, "basis", basis)

    @property
    def n_basis(self) -> int:
        """Count spatial basis primitives.

        Returns:
            int: Number of spatial basis functions.
        """
        return len(self.basis)

    @property
    def molecular_charge(self) -> int:
        """Calculate the net molecular charge.

        Returns:
            int: Nuclear charge minus electron count, in units of the proton charge.
        """
        return self.molecule.total_nuclear_charge - self.occupations.n_electrons
