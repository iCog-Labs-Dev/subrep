"""
Certificate storage backed by a real Hyperon MeTTA space.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from hyperon import MeTTa, ExpressionAtom, SymbolAtom

from certification.certificate_schema import Certificate
from certification.metta_bridge import atom_to_cert, cert_to_atom, parse_atom, serialize_atom
from utils.cone_utils import validate_simplex_weights


def _space_atom(certificate: Certificate) -> Any:
    """The certificate as an atom built by the MeTTa parser.

    Parsed atoms hold numbers and strings as Hyperon's own grounded values.
    Atoms built from Python-wrapped values cannot be reliably removed from a
    space, and spaces holding a few dozen of them crash on scan (observed with
    hyperon 0.2.10).
    """
    return parse_atom(serialize_atom(cert_to_atom(certificate)))


class CertificateStore:
    """Manage admitted skill certificates in a Hyperon space."""

    def __init__(self, space: Optional[Any] = None):
        # Keep a runner for parsing/space lifecycle.
        self._metta = MeTTa()
        # Default to this runner's program space unless caller injects one.
        self._space = space if space is not None else self._metta.space()
        # The Python index is the source of truth for adds, lookups and
        # removals; Hyperon remains the backing audit space. The space is
        # scanned only when a caller injects an existing one, on load, and on
        # an explicit resync().
        self._certificates: dict[str, Certificate] = {}
        self._atoms_by_skill: dict[str, Any] = {}
        if space is not None:
            self.resync()

    def resync(self) -> None:
        """Refresh Python indices from the Hyperon backing space."""
        self._certificates.clear()
        self._atoms_by_skill.clear()

        for atom in self._certificate_atoms():
            try:
                cert = atom_to_cert(atom)
            except ValueError:
                continue
            if cert.skill_id in self._certificates:
                # Skill IDs are unique store keys. Keep the first valid backing
                # atom and remove stale duplicates so future scans stay clean.
                self._space.remove_atom(atom)
                continue
            self._certificates[cert.skill_id] = cert
            self._atoms_by_skill[cert.skill_id] = atom

    def add(self, certificate: Certificate) -> bool:
        """Add a certificate if its skill_id is not already present."""
        # Skill IDs are treated as unique store keys.
        if self.contains(certificate.skill_id):
            return False
        atom = _space_atom(certificate)
        self._space.add_atom(atom)
        self._certificates[certificate.skill_id] = certificate
        self._atoms_by_skill[certificate.skill_id] = atom
        return True

    def contains(self, skill_id: str) -> bool:
        return skill_id in self._certificates

    def get_certificate(self, skill_id: str) -> Optional[Certificate]:
        """Return certificate by skill_id, or None when missing."""
        return self._certificates.get(skill_id)

    def query_by_gate_type(self, gate_type: str) -> list[Certificate]:
        """Return certificates matching gate type ('CDS', 'PDS' or 'CVAR')."""
        # Normalize input to match schema normalization behavior.
        normalized = gate_type.strip().upper()
        if normalized not in {"CDS", "PDS", "CVAR"}:
            raise ValueError(f"gate_type must be 'CDS', 'PDS' or 'CVAR', got {gate_type!r}")

        return [c for c in self.load_all() if c.gate_type == normalized]

    def query_by_weights(self, weights: list[float]) -> list[Certificate]:
        """
        Return certificates admissible under given simplex weights.

        CDS certificates are globally admitted under valid simplex constraints.
        PDS certificates are checked with: delta_r + w^T delta_n >= -epsilon.
        Certificates whose objective count differs from the weight vector are
        never returned. CVAR certificates are never returned either: their
        admission depends on the MDN's weight distribution, which a single
        weight vector does not describe.
        """
        w = self._validated_weights_array(weights)
        results: list[Certificate] = []

        for cert in self.load_all():
            if len(cert.delta_n) != w.size or cert.gate_type == "CVAR":
                continue
            if cert.gate_type == "CDS":
                # CDS is globally admissible under the simplex assumption.
                results.append(cert)
                continue
            # PDS check from project task: delta_r + w^T delta_n >= -epsilon.
            score = float(cert.delta_r) + float(np.dot(w, np.asarray(cert.delta_n, dtype=float)))
            if score >= -float(cert.epsilon):
                results.append(cert)
        return results


    def remove_skill(self, skill_id: str) -> bool:
        """Remove a certificate by skill_id. Returns False when missing."""
        atom = self._atoms_by_skill.pop(skill_id, None)
        if atom is None:
            atom = self._find_certificate_atom(skill_id)
            if atom is None:
                self._certificates.pop(skill_id, None)
                return False
        self._certificates.pop(skill_id, None)
        self._space.remove_atom(atom)
        return True

    def load_all(self) -> list[Certificate]:
        """Load all certificate atoms and convert them to certificate objects."""
        return list(self._certificates.values())

    def count(self) -> int:
        return len(self._certificates)

    def get_all_skill_ids(self) -> list[str]:
        """Return all skill IDs in the store."""
        return list(self._certificates.keys())

    def save_to_file(self, path: str | Path) -> None:
        """Persist all certificates as one deterministic expression per line."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        # Deterministic representation is useful for auditing and diffing.
        lines = [serialize_atom(cert_to_atom(cert)) for cert in self.load_all()]
        content = "\n".join(lines)
        if content:
            content += "\n"
        file_path.write_text(content, encoding="utf-8")

    def load_from_file(self, path: str | Path) -> None:
        """
        Replace current store content with certificates loaded from file.

        Duplicate skill_id entries inside the file are rejected.
        """
        file_path = Path(path)
        raw_text = file_path.read_text(encoding="utf-8")
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

        # Parse and validate first.
        parsed_certs: list[Certificate] = []
        seen: set[str] = set()
        for line in lines:
            atom = parse_atom(line)
            cert = atom_to_cert(atom)
            if cert.skill_id in seen:
                raise ValueError(f"Duplicate skill_id in file: {cert.skill_id}")
            seen.add(cert.skill_id)
            parsed_certs.append(cert)

        # Replace semantics: remove all current certificate atoms from the
        # backing space, including any atoms not tracked by Python indices,
        # then index exactly what the file holds.
        for atom in self._certificate_atoms():
            self._space.remove_atom(atom)
        self._certificates.clear()
        self._atoms_by_skill.clear()
        for cert in parsed_certs:
            atom = _space_atom(cert)
            self._space.add_atom(atom)
            self._certificates[cert.skill_id] = cert
            self._atoms_by_skill[cert.skill_id] = atom

    def _certificate_atoms(self) -> list[Any]:
        return [atom for atom in self._space.get_atoms() if self._is_certificate_atom(atom)]

    @staticmethod
    def _is_certificate_atom(atom: Any) -> bool:
        if not isinstance(atom, ExpressionAtom):
            return False
        children = atom.get_children()
        return bool(children) and isinstance(children[0], SymbolAtom) and children[0].get_name() == "Certificate"

    def _find_certificate_atom(self, skill_id: str) -> Optional[Any]:
        # Resolve by decoded certificate content, not by raw atom string shape.
        for atom in self._certificate_atoms():
            try:
                cert = atom_to_cert(atom)
            except ValueError:
                continue
            if cert.skill_id == skill_id:
                return atom
        return None

    @staticmethod
    def _validated_weights_array(weights: list[float]) -> np.ndarray:
        """Validate and return a simplex weight array for any M >= 2.

        Widened from an exactly-two-objective check so certificates carrying
        M > 2 motive vectors can be queried. M = 2 behavior is unchanged: a
        valid length-2 simplex vector still passes, and every previously
        rejected length-2 input is still rejected by validate_simplex_weights.
        """
        if weights is None:
            raise ValueError("weights must not be None")
        arr = np.asarray(weights, dtype=float)
        if arr.ndim != 1 or arr.shape[0] < 2:
            raise ValueError(
                f"weights must be a vector of length >= 2, got shape {arr.shape}"
            )
        if not validate_simplex_weights(arr):
            raise ValueError(
                "weights must be a valid simplex vector (finite, non-negative, sum to 1)"
            )
        return arr
