"""DynoChem "Regressed UNIFAC" per-solute solubility model.

Implements :class:`msol.models.SolubilityModel` for the few-shot comparison
(``scripts/05_few_shot_comparison.py``): each solute's fusion parameters
(``dH_fus``/``T_m``) and its
solute<->solvent-group interactions are fit from that solute's own support
measurements, then the held-out (query) curves are predicted.

The method (Scale-up Systems / DynoChem): rather than fragmenting the *solute*
into standard UNIFAC subgroups -- which routinely fails for pharmaceutically
relevant molecules -- the whole solute is treated as a single *new* UNIFAC main
group. Its size/area parameters ``R``/``Q`` come from structure (van der Waals
volume/area, Bondi normalization) and the solute<->solvent-group interactions are
fit to measured data (uncovered groups default to zero interaction; symmetric).
Only the solvents -- common and reliably fragmentable -- are fragmented.

Solubility is predicted from::

    ln x_sat   = ln x_ideal - ln gamma_solute
    ln x_ideal = (dH_fus / R) * (1 / T_m - 1 / T)

The ``Fragmenter`` class (group-contribution SMARTS fragmentation) is taken from
https://github.com/simonmb/fragmentation_algorithm/tree/master

Ordered solvent systems, dilute compositions and all parameter-independent
UNIFAC terms are prepared once. Objective evaluations use thermo's original
numeric routines with reusable work buffers; compositions share only the
interaction/temperature calculation. Worker-local structure/fragment caches
contain no fitted interactions, and transient numeric buffers are not pickled.
"""

from __future__ import annotations

import logging
import marshal as marshal
import operator
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from lmfit import Parameters, minimize
from rdkit import Chem
from rdkit.Chem import rdmolops

from msol.models.base import SolubilityModel
from msol.utils import canonicalize_smiles, get_density, get_mw

logger = logging.getLogger(__name__)

# Ideal gas constant in J / (mol K)
_R = 8.314462618
# Invalid thermodynamic evaluations must never look like perfectly fitted points.
# This is a numerical-domain penalty, not a fit-quality acceptance threshold.
_INVALID_RESIDUAL = 1e6


class Fragmenter:
    def __init__(
        self,
        fragmentation_scheme={},
        fragmentation_scheme_order=None,
        match_hydrogens=False,
        algorithm="",
        n_atoms_cuttoff=-1,
        function_to_choose_fragmentation=None,
        n_max_fragmentations_to_find=-1,
    ):
        if type(fragmentation_scheme) is not dict:
            raise TypeError(
                "fragmentation_scheme must be a dctionary with integers as keys and either strings or list of strings as values."
            )

        if len(fragmentation_scheme) == 0:
            raise ValueError("fragmentation_scheme must be provided.")

        if algorithm not in ["simple", "complete", "combined"]:
            raise ValueError("Algorithm must be either simple ,complete or combined.")

        if algorithm == "simple":
            if n_max_fragmentations_to_find != -1:
                raise ValueError(
                    "Setting n_max_fragmentations_to_find only makes sense with complete or combined algorithm."
                )

        self.algorithm = algorithm

        if algorithm in ["combined", "complete"]:
            if n_atoms_cuttoff == -1:
                raise ValueError(
                    "n_atoms_cuttoff needs to be specified for complete or combined algorithms."
                )

            if not function_to_choose_fragmentation:
                raise ValueError(
                    "function_to_choose_fragmentation needs to be specified for complete or combined algorithms."
                )

            if not callable(function_to_choose_fragmentation):
                raise TypeError(
                    "function_to_choose_fragmentation needs to be a function."
                )
            else:
                if type(function_to_choose_fragmentation([{}, {}])) not in [
                    dict,
                    list,
                ]:
                    raise TypeError(
                        "function_to_choose_fragmentation needs to take a list of fragmentations and return one fragmentation or a list of fragmentations."
                    )

            if n_max_fragmentations_to_find != -1:
                if n_max_fragmentations_to_find < 1:
                    raise ValueError(
                        "n_max_fragmentations_to_find has to be 1 or higher."
                    )

        if fragmentation_scheme_order is None:
            fragmentation_scheme_order = list(
                fragmentation_scheme
            )  # sort to get reproducible results
            if algorithm in ["simple", "combined"]:
                warnings.warn(
                    "No especific fragmentation_scheme_order was given, you might get better results if you specify the order in which the groups are searched for."
                )

        self.n_max_fragmentations_to_find = n_max_fragmentations_to_find

        self.n_atoms_cuttoff = n_atoms_cuttoff

        self.match_hydrogens = match_hydrogens

        self.fragmentation_scheme = fragmentation_scheme

        self.function_to_choose_fragmentation = function_to_choose_fragmentation

        # create a lookup dictionaries to faster finding a group number
        self._fragmentation_scheme_group_number_lookup = {}
        self._fragmentation_scheme_pattern_lookup = {}
        self.fragmentation_scheme_order = fragmentation_scheme_order

        for group_number, list_SMARTS in fragmentation_scheme.items():
            if type(list_SMARTS) is not list:
                list_SMARTS = [list_SMARTS]

            for SMARTS in list_SMARTS:
                if SMARTS != "":
                    self._fragmentation_scheme_group_number_lookup[SMARTS] = (
                        group_number
                    )

                    mol_SMARTS = Chem.MolFromSmarts(SMARTS)
                    self._fragmentation_scheme_pattern_lookup[SMARTS] = mol_SMARTS

    # does a substructure match and then checks whether the match
    # is adjacent to previous matches
    @classmethod
    def get_substruct_matches(
        cls,
        mol_searched_for: Chem.Mol,
        mol_searched_in: Chem.Mol,
        atomIdxs_to_which_new_matches_have_to_be_adjacent,
    ):
        valid_matches = []

        if mol_searched_in.GetNumAtoms() >= mol_searched_for.GetNumAtoms():
            matches = mol_searched_in.GetSubstructMatches(mol_searched_for)

            if matches:
                for match in matches:
                    add_this_match = True
                    if len(atomIdxs_to_which_new_matches_have_to_be_adjacent) > 0:
                        add_this_match = False

                        for i in match:
                            for neighbor in mol_searched_in.GetAtomWithIdx(
                                i
                            ).GetNeighbors():
                                if (
                                    neighbor.GetIdx()
                                    in atomIdxs_to_which_new_matches_have_to_be_adjacent
                                ):
                                    add_this_match = True
                                    break

                    if add_this_match:
                        valid_matches.append(match)

        return valid_matches

    # count heavier isotopes of hydrogen correctly
    @classmethod
    def get_heavy_atom_count(cls, mol):
        heavy_atom_count = 0
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 1:
                heavy_atom_count += 1

        return heavy_atom_count

    def fragment(self, SMILES_or_molecule: str):
        if type(SMILES_or_molecule) is str:
            mol_SMILES = Chem.MolFromSmiles(SMILES_or_molecule)
            mol_SMILES = Chem.AddHs(mol_SMILES) if self.match_hydrogens else mol_SMILES
            is_valid_SMILES = mol_SMILES is not None

            if not is_valid_SMILES:
                raise ValueError("Following SMILES is not valid: " + SMILES_or_molecule)

        else:
            mol_SMILES = SMILES_or_molecule

        # iterate over all separated molecules
        success = []
        fragmentation = {}
        fragmentation_matches = {}
        for mol in rdmolops.GetMolFrags(mol_SMILES, asMols=True):
            this_mol_fragmentation, this_mol_success = self.__get_fragmentation(mol)

            for SMARTS, matches in this_mol_fragmentation.items():
                group_number = self._fragmentation_scheme_group_number_lookup[SMARTS]

                if group_number not in fragmentation:
                    fragmentation[group_number] = 0
                    fragmentation_matches[group_number] = []

                fragmentation[group_number] += len(matches)
                fragmentation_matches[group_number].extend(matches)

            success.append(this_mol_success)

        return fragmentation, all(success), fragmentation_matches

    def fragment_complete(self, SMILES_or_molecule):
        if type(SMILES_or_molecule) is str:
            mol_SMILES = Chem.MolFromSmiles(SMILES_or_molecule)
            mol_SMILES = Chem.AddHs(mol_SMILES) if self.match_hydrogens else mol_SMILES
            is_valid_SMILES = mol_SMILES is not None

            if not is_valid_SMILES:
                raise ValueError("Following SMILES is not valid: " + SMILES_or_molecule)

        else:
            mol_SMILES = SMILES_or_molecule

        if len(rdmolops.GetMolFrags(mol_SMILES)) != 1:
            raise ValueError(
                "fragment_complete does not accept multifragment molecules."
            )

        temp_fragmentations, success = self.__complete_fragmentation(mol_SMILES)

        fragmentations = []
        fragmentations_matches = []
        for temp_fragmentation in temp_fragmentations:
            fragmentation = {}
            fragmentation_matches = {}
            for SMARTS, matches in temp_fragmentation.items():
                group_number = self._fragmentation_scheme_group_number_lookup[SMARTS]

                fragmentation[group_number] = len(matches)
                fragmentation_matches[group_number] = matches

            fragmentations.append(fragmentation)
            fragmentations_matches.append(fragmentation_matches)

        return fragmentations, success, fragmentations_matches

    def __get_fragmentation(self, mol_SMILES):
        success = False
        fragmentation = {}
        if self.algorithm in ["simple", "combined"]:
            fragmentation, success = self.__simple_fragmentation(mol_SMILES)

        if success:
            return fragmentation, success

        if self.algorithm in ["combined", "complete"]:
            fragmentations, success = self.__complete_fragmentation(mol_SMILES)

            if success:
                fragmentation = self.function_to_choose_fragmentation(fragmentations)

        return fragmentation, success

    def __simple_fragmentation(self, mol_SMILES):
        if self.match_hydrogens:
            target_atom_count = len(mol_SMILES.GetAtoms())
        else:
            target_atom_count = Fragmenter.get_heavy_atom_count(mol_SMILES)

        success = False
        fragmentation = {}

        fragmentation, atomIdxs_included_in_fragmentation = (
            self.__search_non_overlapping_solution(mol_SMILES, {}, set(), set())
        )
        success = len(atomIdxs_included_in_fragmentation) == target_atom_count

        # if not successful, clean up molecule and search again
        level = 1
        while not success:
            fragmentation_so_far, atomIdxs_included_in_fragmentation_so_far = (
                Fragmenter.__clean_molecule_surrounding_unmatched_atoms(
                    mol_SMILES,
                    fragmentation,
                    atomIdxs_included_in_fragmentation,
                    level,
                )
            )
            level += 1

            if len(atomIdxs_included_in_fragmentation_so_far) == 0:
                break

            fragmentation_so_far, atomIdxs_included_in_fragmentation_so_far = (
                self.__search_non_overlapping_solution(
                    mol_SMILES,
                    fragmentation_so_far,
                    atomIdxs_included_in_fragmentation_so_far,
                    atomIdxs_included_in_fragmentation_so_far,
                )
            )

            success = (
                len(atomIdxs_included_in_fragmentation_so_far) == target_atom_count
            )

            if success:
                fragmentation = fragmentation_so_far

        return fragmentation, success

    def __search_non_overlapping_solution(
        self,
        mol_searched_in,
        fragmentation,
        atomIdxs_included_in_fragmentation,
        atomIdxs_to_which_new_matches_have_to_be_adjacent,
    ):
        n_atomIdxs_included_in_fragmentation = (
            len(atomIdxs_included_in_fragmentation) - 1
        )

        while n_atomIdxs_included_in_fragmentation != len(
            atomIdxs_included_in_fragmentation
        ):
            n_atomIdxs_included_in_fragmentation = len(
                atomIdxs_included_in_fragmentation
            )

            for group_number in self.fragmentation_scheme_order:
                list_SMARTS = self.fragmentation_scheme[group_number]
                if type(list_SMARTS) is not list:
                    list_SMARTS = [list_SMARTS]

                for SMARTS in list_SMARTS:
                    if SMARTS != "":
                        fragmentation, atomIdxs_included_in_fragmentation = (
                            self.__get_next_non_overlapping_match(
                                mol_searched_in,
                                SMARTS,
                                fragmentation,
                                atomIdxs_included_in_fragmentation,
                                atomIdxs_to_which_new_matches_have_to_be_adjacent,
                            )
                        )

        return fragmentation, atomIdxs_included_in_fragmentation

    def __get_next_non_overlapping_match(
        self,
        mol_searched_in,
        SMARTS,
        fragmentation,
        atomIdxs_included_in_fragmentation,
        atomIdxs_to_which_new_matches_have_to_be_adjacent,
    ):
        mol_searched_for = self._fragmentation_scheme_pattern_lookup[SMARTS]

        if atomIdxs_to_which_new_matches_have_to_be_adjacent:
            matches = Fragmenter.get_substruct_matches(
                mol_searched_for,
                mol_searched_in,
                atomIdxs_to_which_new_matches_have_to_be_adjacent,
            )
        else:
            matches = Fragmenter.get_substruct_matches(
                mol_searched_for, mol_searched_in, set()
            )

        if matches:
            for match in matches:
                all_atoms_of_new_match_are_unassigned = (
                    atomIdxs_included_in_fragmentation.isdisjoint(match)
                )

                if all_atoms_of_new_match_are_unassigned:
                    if SMARTS not in fragmentation:
                        fragmentation[SMARTS] = []

                    fragmentation[SMARTS].append(match)
                    atomIdxs_included_in_fragmentation.update(match)

        return fragmentation, atomIdxs_included_in_fragmentation

    @classmethod
    def __clean_molecule_surrounding_unmatched_atoms(
        cls,
        mol_searched_in,
        fragmentation,
        atomIdxs_included_in_fragmentation,
        level,
    ):
        for i in range(0, level):
            atoms_missing = set(
                range(0, Fragmenter.get_heavy_atom_count(mol_searched_in))
            ).difference(atomIdxs_included_in_fragmentation)

            new_fragmentation = marshal.loads(marshal.dumps(fragmentation))

            for atomIdx in atoms_missing:
                for neighbor in mol_searched_in.GetAtomWithIdx(atomIdx).GetNeighbors():
                    for smart, atoms_found in fragmentation.items():
                        for atoms in atoms_found:
                            if neighbor.GetIdx() in atoms:
                                if smart in new_fragmentation:
                                    if new_fragmentation[smart].count(atoms) > 0:
                                        new_fragmentation[smart].remove(atoms)

                        if smart in new_fragmentation:
                            if len(new_fragmentation[smart]) == 0:
                                new_fragmentation.pop(smart)

            new_atomIdxs_included_in_fragmentation = set()
            for i in new_fragmentation.values():
                for j in i:
                    new_atomIdxs_included_in_fragmentation.update(j)

            atomIdxs_included_in_fragmentation = new_atomIdxs_included_in_fragmentation
            fragmentation = new_fragmentation

        return fragmentation, atomIdxs_included_in_fragmentation

    def __complete_fragmentation(self, mol_SMILES):
        heavy_atom_count = Fragmenter.get_heavy_atom_count(mol_SMILES)

        if heavy_atom_count > self.n_atoms_cuttoff:
            return {}, False

        completed_fragmentations = []
        groups_leading_to_incomplete_fragmentations = []
        (
            completed_fragmentations,
            groups_leading_to_incomplete_fragmentations,
            incomplete_fragmentation_found,
        ) = self.__get_next_non_overlapping_adjacent_match_recursively(
            mol_SMILES,
            heavy_atom_count,
            completed_fragmentations,
            groups_leading_to_incomplete_fragmentations,
            {},
            set(),
            set(),
            self.n_max_fragmentations_to_find,
        )
        success = len(completed_fragmentations) > 0

        return completed_fragmentations, success

    def __get_next_non_overlapping_adjacent_match_recursively(
        self,
        mol_searched_in,
        heavy_atom_count,
        completed_fragmentations,
        groups_leading_to_incomplete_fragmentations,
        fragmentation_so_far,
        atomIdxs_included_in_fragmentation_so_far,
        atomIdxs_to_which_new_matches_have_to_be_adjacent,
        n_max_fragmentations_to_find=-1,
    ):
        n_completed_fragmentations = len(completed_fragmentations)
        incomplete_fragmentation_found = False
        complete_fragmentation_found = False

        if len(completed_fragmentations) == n_max_fragmentations_to_find:
            return (
                completed_fragmentations,
                groups_leading_to_incomplete_fragmentations,
                incomplete_fragmentation_found,
            )

        for group_number in self.fragmentation_scheme_order:
            list_SMARTS = self.fragmentation_scheme[group_number]

            if complete_fragmentation_found:
                break

            if type(list_SMARTS) is not list:
                list_SMARTS = [list_SMARTS]

            for SMARTS in list_SMARTS:
                if complete_fragmentation_found:
                    break

                if SMARTS != "":
                    matches = Fragmenter.get_substruct_matches(
                        self._fragmentation_scheme_pattern_lookup[SMARTS],
                        mol_searched_in,
                        atomIdxs_included_in_fragmentation_so_far,
                    )

                    for match in matches:
                        # only allow non-overlapping matches
                        all_atoms_are_unassigned = (
                            atomIdxs_included_in_fragmentation_so_far.isdisjoint(match)
                        )
                        if not all_atoms_are_unassigned:
                            continue

                        # only allow matches that do not contain groups leading to incomplete matches
                        for (
                            groups_leading_to_incomplete_fragmentation
                        ) in groups_leading_to_incomplete_fragmentations:
                            if Fragmenter.__is_fragmentation_subset_of_other_fragmentation(
                                groups_leading_to_incomplete_fragmentation,
                                fragmentation_so_far,
                            ):
                                return (
                                    completed_fragmentations,
                                    groups_leading_to_incomplete_fragmentations,
                                    incomplete_fragmentation_found,
                                )

                        # only allow matches that will lead to new fragmentations
                        use_this_match = True
                        n_found_groups = len(fragmentation_so_far)

                        for completed_fragmentation in completed_fragmentations:
                            if SMARTS not in completed_fragmentation:
                                continue

                            if n_found_groups == 0:
                                use_this_match = not Fragmenter.__is_match_contained_in_fragmentation(
                                    match, SMARTS, completed_fragmentation
                                )
                            else:
                                if Fragmenter.__is_fragmentation_subset_of_other_fragmentation(
                                    fragmentation_so_far,
                                    completed_fragmentation,
                                ):
                                    use_this_match = not Fragmenter.__is_match_contained_in_fragmentation(
                                        match, SMARTS, completed_fragmentation
                                    )

                            if not use_this_match:
                                break

                        if not use_this_match:
                            continue

                        # make a deepcopy here, otherwise the variables are modified down the road
                        # marshal is used here because it works faster than copy.deepcopy
                        this_SMARTS_fragmentation_so_far = marshal.loads(
                            marshal.dumps(fragmentation_so_far)
                        )
                        this_SMARTS_atomIdxs_included_in_fragmentation_so_far = (
                            atomIdxs_included_in_fragmentation_so_far.copy()
                        )

                        if SMARTS not in this_SMARTS_fragmentation_so_far:
                            this_SMARTS_fragmentation_so_far[SMARTS] = []

                        this_SMARTS_fragmentation_so_far[SMARTS].append(match)
                        this_SMARTS_atomIdxs_included_in_fragmentation_so_far.update(
                            match
                        )

                        # only allow matches that do not contain groups leading to incomplete matches
                        for (
                            groups_leading_to_incomplete_match
                        ) in groups_leading_to_incomplete_fragmentations:
                            if Fragmenter.__is_fragmentation_subset_of_other_fragmentation(
                                groups_leading_to_incomplete_match,
                                this_SMARTS_fragmentation_so_far,
                            ):
                                use_this_match = False
                                break

                        if not use_this_match:
                            continue

                        # if the complete molecule has not been fragmented, continue to do so
                        if (
                            len(this_SMARTS_atomIdxs_included_in_fragmentation_so_far)
                            < heavy_atom_count
                        ):
                            (
                                completed_fragmentations,
                                groups_leading_to_incomplete_fragmentations,
                                incomplete_fragmentation_found,
                            ) = self.__get_next_non_overlapping_adjacent_match_recursively(
                                mol_searched_in,
                                heavy_atom_count,
                                completed_fragmentations,
                                groups_leading_to_incomplete_fragmentations,
                                this_SMARTS_fragmentation_so_far,
                                this_SMARTS_atomIdxs_included_in_fragmentation_so_far,
                                this_SMARTS_atomIdxs_included_in_fragmentation_so_far,
                                n_max_fragmentations_to_find,
                            )
                            break

                        # if the complete molecule has been fragmented, save and return
                        if (
                            len(this_SMARTS_atomIdxs_included_in_fragmentation_so_far)
                            == heavy_atom_count
                        ):
                            completed_fragmentations.append(
                                this_SMARTS_fragmentation_so_far
                            )
                            complete_fragmentation_found = True
                            break

        # if until here no new fragmentation was found check whether an incomplete fragmentation was found
        if n_completed_fragmentations == len(completed_fragmentations):
            if not incomplete_fragmentation_found:
                incomplete_matched_groups = {}

                if len(atomIdxs_included_in_fragmentation_so_far) > 0:
                    unassignes_atom_idx = set(range(0, heavy_atom_count)).difference(
                        atomIdxs_included_in_fragmentation_so_far
                    )
                    for atom_idx in unassignes_atom_idx:
                        neighbor_atoms_idx = [
                            i.GetIdx()
                            for i in mol_searched_in.GetAtomWithIdx(
                                atom_idx
                            ).GetNeighbors()
                        ]

                        for neighbor_atom_idx in neighbor_atoms_idx:
                            for (
                                found_smarts,
                                found_matches,
                            ) in fragmentation_so_far.items():
                                for found_match in found_matches:
                                    if neighbor_atom_idx in found_match:
                                        if (
                                            found_smarts
                                            not in incomplete_matched_groups
                                        ):
                                            incomplete_matched_groups[found_smarts] = []

                                        if (
                                            found_match
                                            not in incomplete_matched_groups[
                                                found_smarts
                                            ]
                                        ):
                                            incomplete_matched_groups[
                                                found_smarts
                                            ].append(found_match)

                    is_subset_of_groups_already_found = False
                    indexes_to_remove = []

                    for idx, groups_leading_to_incomplete_match in enumerate(
                        groups_leading_to_incomplete_fragmentations
                    ):
                        is_subset_of_groups_already_found = (
                            Fragmenter.__is_fragmentation_subset_of_other_fragmentation(
                                incomplete_matched_groups,
                                groups_leading_to_incomplete_match,
                            )
                        )
                        if is_subset_of_groups_already_found:
                            indexes_to_remove.append(idx)

                    for index in sorted(indexes_to_remove, reverse=True):
                        del groups_leading_to_incomplete_fragmentations[index]

                    groups_leading_to_incomplete_fragmentations.append(
                        incomplete_matched_groups
                    )
                    groups_leading_to_incomplete_fragmentations = sorted(
                        groups_leading_to_incomplete_fragmentations, key=len
                    )

                    incomplete_fragmentation_found = True

        return (
            completed_fragmentations,
            groups_leading_to_incomplete_fragmentations,
            incomplete_fragmentation_found,
        )

    @classmethod
    def __is_fragmentation_subset_of_other_fragmentation(
        cls, fragmentation, other_fragmentation
    ):
        n_found_groups = len(fragmentation)
        n_found_other_groups = len(other_fragmentation)

        if n_found_groups == 0:
            return False

        if n_found_other_groups < n_found_groups:
            return False

        n_found_SMARTS_that_are_subset = 0
        for found_SMARTS, _ in fragmentation.items():
            if found_SMARTS in other_fragmentation:
                found_matches_set = set(
                    frozenset(i) for i in fragmentation[found_SMARTS]
                )
                found_other_matches_set = set(
                    frozenset(i) for i in other_fragmentation[found_SMARTS]
                )

                if found_matches_set.issubset(found_other_matches_set):
                    n_found_SMARTS_that_are_subset += 1
            else:
                return False

        return n_found_SMARTS_that_are_subset == n_found_groups

    @classmethod
    def __is_match_contained_in_fragmentation(cls, match, SMARTS, fragmentation):
        if SMARTS not in fragmentation:
            return False

        found_matches_set = set(frozenset(i) for i in fragmentation[SMARTS])
        match_set = set(match)

        return match_set in found_matches_set


def _fewest_groups(fragmentations):
    """Choose the fragmentation with the fewest groups (used by ``Fragmenter``)."""
    scored = {i: len(frag) for i, frag in enumerate(fragmentations)}
    best_i = min(scored.items(), key=operator.itemgetter(1))[0]
    return fragmentations[best_i]


# Bondi normalization constants (DynoChem PDF, Appendix A): convert van der Waals
# volume (A^3/molecule) and area (A^2/molecule) into UNIFAC R and Q.
_VDW_VOLUME_TO_R = 25.19
_VDW_AREA_TO_Q = 41.51

# Synthetic UNIFAC ids for the whole-molecule solute "group". Kept well clear of the
# real subgroup / main-group id ranges so they never collide with the standard tables.
_SOLUTE_SUB = 9001
_SOLUTE_MAIN = 900


@lru_cache(maxsize=1)
def _worker_fragmenter(table_hash):
    from thermo.unifac import UFSG

    return Fragmenter(
        {g.group_id: g.smarts for g in UFSG.values()},
        function_to_choose_fragmentation=_fewest_groups,
        n_atoms_cuttoff=100,
        algorithm="complete",
    )


@lru_cache(maxsize=4096)
def _worker_fragment(smiles, table_hash):
    try:
        fragmentation, success, _ = _worker_fragmenter(table_hash).fragment(smiles)
        if success and fragmentation:
            return tuple(fragmentation.items())
    except Exception as exc:
        logger.debug("Fragmentation failed for %s: %s", smiles, exc)
    return None


@lru_cache(maxsize=4096)
def _worker_solute_rq(smiles, embed_seed, geometry_config, table_hash):
    from rdkit.Chem import AllChem, Descriptors

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            mol_h = Chem.AddHs(mol)
            if AllChem.EmbedMolecule(mol_h, randomSeed=embed_seed) == 0:
                v_vdw = AllChem.ComputeMolVolume(mol_h)
                a_vdw = Descriptors.LabuteASA(mol)
                r = v_vdw / _VDW_VOLUME_TO_R
                q = a_vdw / _VDW_AREA_TO_Q
                if np.isfinite(r) and np.isfinite(q) and r > 0 and q > 0:
                    return float(r), float(q)
    except Exception as exc:
        logger.debug("R/Q estimation failed for %s: %s", smiles, exc)
    return None


@lru_cache(maxsize=1)
def _worker_subgroup_main(table_hash):
    from thermo.unifac import UFSG

    return tuple((g.group_id, g.main_group_id) for g in UFSG.values())


@dataclass
class Unifac(SolubilityModel):
    """DynoChem "Regressed UNIFAC" per-solute solubility model.

    The whole solute is a single new UNIFAC main group; its ``R``/``Q`` come from
    structure (van der Waals volume/area, Bondi normalization) and are held fixed.
    The solute<->solvent-group interactions plus the fusion parameters ``dH_fus``
    /``T_m`` are fit per solute against measured solubility (log-concentration
    space, ``lmfit``). Only the solvents are fragmented; uncovered solvent main
    groups default to zero interaction and the interaction is symmetric
    (``a_ij == a_ji``). :meth:`predict` returns linear mol/L.

    Parameters
    ----------
    canonicalize_smiles : bool
        Canonicalize SMILES before fragmentation / R,Q estimation.
    handle_unknown_solutes : {"error", "warn", "ignore"}
        Behaviour when predicting for a solute that was not fit (or whose R,Q could
        not be estimated). ``"error"`` raises, otherwise the prediction is ``NaN``.
    max_solubility : float | None
        Upper clip (mol/L) applied to predictions.
    fully_dissolved_column : str | None
        Explicit boolean lower-bound flags; required when masking is enabled.
    mask_fully_dissolved : bool
        Opt in to one-sided log residuals for flagged lower bounds. Defaults to
        signed exact-data residuals, ignoring any flag column.
    dh_fus_init, t_m_init : float
        Initial guesses for the fusion enthalpy (J/mol) and melting temperature (K).
    dh_fus_bounds, t_m_bounds : tuple[float, float]
        Bounds for the fitted fusion parameters.
    single_temperature_tol : float
        If all of a solute's measurements fall within this temperature range (K),
        the fusion term collapses to a single constant and ``dH_fus``/``T_m`` are
        not separately identifiable; a single ideal ``ln x`` offset is fit instead
        (with a warning). Such a fit is only valid at that temperature.
    ln_x_offset_init, ln_x_offset_bounds : float / tuple[float, float]
        Init / bounds for the single ideal ``ln x`` offset (single-temperature
        fits). The upper bound is 0 (ideal solubility mole fraction cannot exceed 1).
    interaction_init, interaction_bounds : float / tuple[float, float]
        Init / bounds for each fitted solute<->solvent-group interaction ``a`` (K).
    embed_seed : int
        Random seed for the rdkit 3D embedding used to estimate the solute vdW volume.
    optimizers : list[str]
        ``lmfit`` methods tried per solute; the best ``chisqr`` is kept.
    """

    canonicalize_smiles: bool = True
    handle_unknown_solutes: Literal["error", "warn", "ignore"] = "warn"
    max_solubility: float | None = None
    fully_dissolved_column: str | None = None
    mask_fully_dissolved: bool = False
    dh_fus_init: float = 25_000.0
    t_m_init: float = 400.0
    dh_fus_bounds: tuple[float, float] = (0.0, 150_000.0)
    t_m_bounds: tuple[float, float] = (273.15, 700.0)
    single_temperature_tol: float = 1.0
    ln_x_offset_init: float = -5.0
    ln_x_offset_bounds: tuple[float, float] = (-50.0, 0.0)
    interaction_init: float = 100.0
    interaction_bounds: tuple[float, float] = (-2000.0, 5000.0)
    embed_seed: int = 1
    # ``leastsq`` (Levenberg-Marquardt) is the default: it handles the many-parameter
    # interaction fit with a finite-difference Jacobian (no Dfun is supplied).
    # Derivative-free methods scale poorly with the number of interaction groups.
    optimizers: list[str] = field(default_factory=lambda: ["leastsq"])

    def __post_init__(self):
        super().__post_init__()
        self._should_predict = False
        # Per-solute fitted parameters:
        #   {solute_smiles: {"dh_fus", "t_m", "R", "Q", "interactions": {main: a}}}
        self.solute_parameters_: dict[str, dict] = {}
        self.solute_fit_diagnostics_: dict[str, dict] = {}
        # Cache: SMILES -> UNIFAC subgroup dict ({group_id: count}) or None on failure
        self._frag_cache: dict[str, dict | None] = {}
        # Cache: SMILES -> (R, Q) or None on failure
        self._rq_cache: dict[str, tuple[float, float] | None] = {}
        self._fragmenter = None
        # Lazily-built subgroup -> main_group_id lookup from the standard UNIFAC table.
        self._subgroup_main: dict[int, int] | None = None
        self._prepared_system_cache = {}
        self._prepared_support_cache = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_prepared_system_cache", None)
        state.pop("_prepared_support_cache", None)
        state["_fragmenter"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._prepared_system_cache = {}
        self._prepared_support_cache = None
        self._fragmenter = None

    # ------------------------------------------------------------------
    # Fragmentation (solvents only)
    # ------------------------------------------------------------------
    def _get_fragmenter(self):
        if self._fragmenter is None:
            from msol.models._unifac_numeric import table_identity

            self._fragmenter = _worker_fragmenter(table_identity())
        return self._fragmenter

    def _subgroup_main_groups(self) -> dict[int, int]:
        """Map every standard UNIFAC subgroup id -> its main group id."""
        if self._subgroup_main is None:
            from msol.models._unifac_numeric import table_identity

            self._subgroup_main = dict(_worker_subgroup_main(table_identity()))
        return self._subgroup_main

    def _canon(self, smiles: str | None) -> str | None:
        if smiles is None or pd.isna(smiles):
            return None
        if self.canonicalize_smiles:
            return canonicalize_smiles(smiles, errors="ignore")
        return smiles

    def _fragment(self, smiles: str | None) -> dict | None:
        """Return the UNIFAC subgroup dict for a solvent SMILES, or ``None`` on failure."""
        if smiles is None or pd.isna(smiles):
            return None
        if smiles in self._frag_cache:
            return self._frag_cache[smiles]
        from msol.models._unifac_numeric import table_identity

        fragmentation = _worker_fragment(smiles, table_identity())
        result = dict(fragmentation) if fragmentation is not None else None
        self._frag_cache[smiles] = result
        return result

    # ------------------------------------------------------------------
    # Solute R / Q from structure (no fragmentation)
    # ------------------------------------------------------------------
    def _solute_rq(self, smiles: str | None) -> tuple[float, float] | None:
        """Estimate the solute UNIFAC ``R`` and ``Q`` from molecular structure.

        ``R`` comes from the rdkit van der Waals volume (Bondi-normalized); ``Q``
        from the Labute approximate surface area. Returns ``None`` if the molecule
        is invalid or a 3D conformer cannot be embedded.
        """
        if smiles is None or pd.isna(smiles):
            return None
        if smiles in self._rq_cache:
            return self._rq_cache[smiles]
        from rdkit import __version__

        from msol.models._unifac_numeric import table_identity

        result = _worker_solute_rq(
            smiles,
            self.embed_seed,
            (__version__, _VDW_VOLUME_TO_R, _VDW_AREA_TO_Q),
            table_identity(),
        )
        self._rq_cache[smiles] = result
        return result

    # ------------------------------------------------------------------
    # Augmented UNIFAC tables + gamma
    # ------------------------------------------------------------------
    def _augmented_tables(
        self, rq: tuple[float, float], interactions: dict[int, float]
    ):
        """Build UNIFAC subgroup/interaction tables augmented with the solute group.

        ``interactions`` maps a solvent main group id -> the (symmetric) interaction
        parameter with the solute group. Main groups absent from the dict keep the
        UNIFAC default of zero interaction.
        """
        from thermo.unifac import UFIP, UFSG, UNIFAC_subgroup

        r, q = rq
        ufsg = dict(UFSG)
        ufsg[_SOLUTE_SUB] = UNIFAC_subgroup(
            group_id=_SOLUTE_SUB,
            group="SOLUTE",
            main_group_id=_SOLUTE_MAIN,
            main_group="SOLUTE",
            R=r,
            Q=q,
        )
        # Shallow-copy the top-level dict and clone only the inner dicts we mutate
        # (the solute main group plus each touched solvent main group). A full
        # ``deepcopy`` here is prohibitively slow when called once per residual
        # evaluation during fitting.
        ufip = dict(UFIP)
        ufip[_SOLUTE_MAIN] = dict(ufip.get(_SOLUTE_MAIN, {}))
        # Self-interaction is zero, as for any UNIFAC main group.
        ufip[_SOLUTE_MAIN][_SOLUTE_MAIN] = 0.0
        for main, a in interactions.items():
            a = float(a)
            ufip[_SOLUTE_MAIN][main] = a
            ufip[main] = dict(ufip.get(main, {}))
            ufip[main][_SOLUTE_MAIN] = a
        return ufsg, ufip

    def _gamma_solute(
        self,
        rq: tuple[float, float],
        interactions: dict[int, float],
        solvent_groups: list[dict],
        solvent_mole_fractions: list[float],
        temperature: float,
        x_solute: float = 1e-4,
    ) -> float | None:
        """Compute the solute activity coefficient via augmented Regressed UNIFAC.

        The solute is placed at a small mole fraction ``x_solute`` and the solvents
        share the remaining ``1 - x_solute`` in proportion to their (normalized)
        mole fractions. Returns ``None`` if any solvent group is missing or the
        solver fails.
        """
        prepared = self._prepare_gamma(
            rq, solvent_groups, solvent_mole_fractions, temperature, x_solute
        )
        return self._evaluate_prepared_gamma(prepared, interactions)

    def _prepare_gamma(self, rq, solvent_groups, fractions, temperature, x_solute=1e-4):
        from msol.models._unifac_numeric import PreparedSystem, table_identity

        if rq is None or not solvent_groups or any(g is None for g in solvent_groups):
            return None
        if sum(fractions) <= 0:
            return None
        key = (
            tuple(rq),
            tuple(tuple(g.items()) for g in solvent_groups),
            float(temperature),
            x_solute,
            table_identity(),
        )
        try:
            system = self._prepared_system_cache.get(key)
            if system is None:
                system = PreparedSystem(
                    rq,
                    solvent_groups,
                    temperature,
                    x_solute,
                    self._augmented_tables(rq, {}),
                )
                self._prepared_system_cache[key] = system
            return system.composition(fractions)
        except Exception as exc:
            logger.debug("UNIFAC preparation failed: %s", exc)
            return None

    @staticmethod
    def _evaluate_prepared_gamma(prepared, interactions):
        if prepared is None:
            return None
        try:
            return prepared.gamma(interactions)
        except Exception as exc:
            logger.debug("UNIFAC gamma computation failed: %s", exc)
            return None

    def _row_solvents(self, row: pd.Series) -> tuple[list[dict | None], list[float]]:
        """Extract per-row solvent group dicts and mole fractions."""
        groups, fractions = [], []
        for smi_col, mf_col in zip(
            self.solvent_smiles_columns, self.mole_fraction_columns
        ):
            smi = self._canon(row.get(smi_col))
            if smi is None:
                continue
            mf = row.get(mf_col)
            if mf is None or pd.isna(mf):
                mf = np.nan
            groups.append(self._fragment(smi))
            fractions.append(float(mf) if not pd.isna(mf) else np.nan)
        # If mole fractions are missing but a single solvent is present, assume pure
        if len(fractions) == 1 and pd.isna(fractions[0]):
            fractions = [1.0]
        return groups, fractions

    def _row_solvent_main_groups(self, solvent_groups: list[dict | None]) -> set[int]:
        """Set of solvent main group ids present in a row (skipping unfragmented)."""
        sub_main = self._subgroup_main_groups()
        mains: set[int] = set()
        for grp in solvent_groups:
            if grp is None:
                continue
            for sub_id in grp:
                main = sub_main.get(sub_id)
                if main is not None:
                    mains.add(main)
        return mains

    # ------------------------------------------------------------------
    # mole fraction <-> concentration (mol/L solvent)
    # ------------------------------------------------------------------
    def _solvent_molar_volume(self, row: pd.Series) -> float | None:
        """Molar volume of the (mixed) solvent in L/mol, from density and MW."""
        vols, fracs = [], []
        for smi_col, mf_col in zip(
            self.solvent_smiles_columns, self.mole_fraction_columns
        ):
            smi = row.get(smi_col)
            if smi is None or pd.isna(smi):
                continue
            mf = row.get(mf_col)
            mf = 1.0 if (mf is None or pd.isna(mf)) else float(mf)
            mw = get_mw(smi)  # g/mol
            if pd.isna(mw):
                continue
            density_row = row.copy()
            density_row["__solvent_mw"] = mw
            density = get_density(
                density_row,
                solvent_col=smi_col,
                mw_column="__solvent_mw",
                temperature_column=self.temperature_column,
            )  # g/mL
            if density is None or pd.isna(density) or density <= 0:
                continue
            molar_volume_l = (mw / density) / 1000.0  # (g/mol)/(g/mL) = mL/mol -> L/mol
            vols.append(molar_volume_l)
            fracs.append(mf)
        if not vols:
            return None
        total = sum(fracs)
        if total <= 0:
            return None
        fracs = [f / total for f in fracs]
        return float(np.dot(vols, fracs))

    # ------------------------------------------------------------------
    # Fusion term
    # ------------------------------------------------------------------
    @staticmethod
    def _ln_x_ideal(dh_fus: float, t_m: float, temperature: np.ndarray) -> np.ndarray:
        return (dh_fus / _R) * (1.0 / t_m - 1.0 / temperature)

    def _ln_x_ideal_from_params(
        self, fusion: dict, temperature: np.ndarray
    ) -> np.ndarray:
        """Ideal ``ln x`` from a stored fusion-parameter dict.

        Supports both parameterizations: the physical ``dh_fus``/``t_m`` pair and
        the collapsed single-temperature ``ln_x_offset`` (temperature-independent).
        """
        if "ln_x_offset" in fusion:
            return np.full(np.shape(temperature), fusion["ln_x_offset"])
        return self._ln_x_ideal(fusion["dh_fus"], fusion["t_m"], temperature)

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------
    @staticmethod
    def _ln_conc_from_ln_x(ln_x: float, v_m: float | None) -> float:
        """Stable ln(mol/L solvent), strictly inside the physical SLE domain.

        Working directly in log space preserves gradients even when ``exp(ln_x)``
        would underflow. ``-expm1(ln_x)`` also avoids cancellation near x=1;
        neither end of the mole-fraction domain is clipped.
        """
        if (
            not np.isfinite(ln_x)
            or ln_x >= 0
            or v_m is None
            or not np.isfinite(v_m)
            or v_m <= 0
        ):
            return np.nan
        return float(ln_x - np.log(-np.expm1(ln_x)) - np.log(v_m))

    def _prepare_numeric_support(self, rq, rows):
        """Prepare row-ordered numeric records before entering the optimizer."""
        cached = self._prepared_support_cache
        if cached is not None and cached[0] is rows and cached[1] == rq:
            return cached[2]
        prepared_rows = [
            self._prepare_gamma(rq, groups, fractions, temperature)
            for temperature, _, groups, fractions, _, _ in rows
        ]
        self._prepared_support_cache = (rows, rq, prepared_rows)
        return prepared_rows

    def _support_ln_concentrations(self, params, rq, rows, main_groups):
        """Evaluate support without replacing invalid thermodynamics by data."""
        fusion = params.valuesdict()
        interactions = {m: fusion[f"a_g{m}"] for m in main_groups}
        predictions = np.full(len(rows), np.nan)
        prepared_rows = self._prepare_numeric_support(rq, rows)
        for i, (temperature, _, _, _, v_m, _) in enumerate(rows):
            gamma = self._evaluate_prepared_gamma(prepared_rows[i], interactions)
            if gamma is None or not np.isfinite(gamma) or gamma <= 0:
                continue
            ln_x_ideal = self._ln_x_ideal_from_params(fusion, temperature)
            predictions[i] = self._ln_conc_from_ln_x(
                float(ln_x_ideal) - np.log(gamma), v_m
            )
        return predictions

    def _residual(self, params, rq, rows, main_groups):
        """Fixed-length natural-log concentration residual, with domain penalties.

        Each row is ``(temperature, ln_conc, solvent_groups, solvent_fracs, v_m,
        is_censored)``. Censored measurements are lower bounds: only predictions
        below them contribute loss. Invalid predictions are penalized even for
        censored rows and are never eligible as final fitted parameters.
        """
        predictions = self._support_ln_concentrations(params, rq, rows, main_groups)
        return self._concentration_residuals(predictions, rows)

    def _concentration_residuals(self, predictions, rows):
        """Apply exact/lower-bound loss only to valid log concentrations."""
        residuals = np.full(len(rows), _INVALID_RESIDUAL)
        for i, (_, ln_conc, _, _, _, is_censored) in enumerate(rows):
            if np.isfinite(predictions[i]):
                residual = predictions[i] - ln_conc
                if np.isfinite(residual):
                    residuals[i] = (
                        min(residual, 0.0)
                        if self.mask_fully_dissolved and is_censored
                        else residual
                    )
        return residuals

    def _candidate_diagnostics(self, result, method, rq, rows, main_groups):
        """Summarize the actual support objective, not optimizer-reported chisqr."""
        predictions = self._support_ln_concentrations(
            result.params, rq, rows, main_groups
        )
        # The public prediction interface is linear concentration. Reject a final
        # candidate if that representation over/underflows on its own support.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            concentrations = np.exp(predictions)
        valid = np.isfinite(predictions) & np.isfinite(concentrations)
        valid &= concentrations > 0
        invalid_count = int(np.count_nonzero(~valid))
        residuals = self._concentration_residuals(predictions, rows)
        objective = float(residuals @ residuals)
        exact_errors, bound_errors = [], []
        for i, (_, observed, _, _, _, is_censored) in enumerate(rows):
            error = (predictions[i] - observed) / np.log(10.0)
            if self.mask_fully_dissolved and is_censored:
                bound_errors.append(min(float(error), 0.0) if valid[i] else np.nan)
            else:
                exact_errors.append(float(error) if valid[i] else np.nan)

        def finite_rmse(errors):
            if not errors or not np.isfinite(errors).all():
                return None
            value = float(np.sqrt(np.mean(np.square(errors))))
            return value if np.isfinite(value) else None

        at_bounds = []
        for name, parameter in result.params.items():
            if not np.isfinite(parameter.value):
                continue
            scale = (
                max(1.0, parameter.max - parameter.min)
                if np.isfinite(parameter.min) and np.isfinite(parameter.max)
                else max(1.0, abs(parameter.value))
            )
            for side, limit in (("lower", parameter.min), ("upper", parameter.max)):
                if np.isfinite(limit) and abs(parameter.value - limit) <= 1e-6 * scale:
                    at_bounds.append(
                        {
                            "parameter": name,
                            "bound": side,
                            "value": float(parameter.value),
                        }
                    )
        parameters_valid = all(
            np.isfinite(parameter.value) for parameter in result.params.values()
        )
        accepted = (
            bool(result.success)
            and parameters_valid
            and invalid_count == 0
            and np.isfinite(objective)
        )
        nfev = getattr(result, "nfev", None)
        return {
            "status": "success" if accepted else "unavailable",
            "reason": (
                ""
                if accepted
                else "invalid_support_predictions"
                if invalid_count
                else "optimizer_failed"
            ),
            "optimizer_method": str(method),
            "optimizer_success": bool(result.success),
            "optimizer_message": str(getattr(result, "message", "")),
            "nfev": int(nfev) if nfev is not None and np.isfinite(nfev) else None,
            "objective_sum_squares": objective if np.isfinite(objective) else None,
            "exact_support_log10_rmse": finite_rmse(exact_errors),
            "exact_support_count": len(exact_errors),
            "censored_support_count": len(bound_errors),
            "lower_bound_violation_log10_rmse": finite_rmse(bound_errors),
            "lower_bound_handling": "one_sided"
            if self.mask_fully_dissolved
            else "exact",
            "parameters_at_bounds": at_bounds,
            "invalid_support_count": invalid_count,
        }

    def _validate_censoring_flags(self, frame: pd.DataFrame):
        if self.mask_fully_dissolved:
            column = self.fully_dissolved_column
            if column is None or column not in frame:
                raise ValueError("Censoring requires a fully dissolved flag column")
            if (
                not frame[column]
                .map(lambda value: isinstance(value, (bool, np.bool_)))
                .all()
            ):
                raise ValueError("Fully dissolved flags must be nonmissing booleans")

    def _prepare_solute_rows(self, group_df: pd.DataFrame):
        """Assemble per-row fitting records and the covered solvent main groups.

        Returns ``(rows, main_groups)`` where ``rows`` is a list of
        ``(temperature, ln_conc, solvent_groups, solvent_fracs, v_m, is_censored)`` for usable
        points (positive measured concentration, fully-fragmented solvents and a
        computable solvent molar volume), and ``main_groups`` is the sorted set of
        solvent main groups seen across them.
        """
        self._validate_censoring_flags(group_df)
        rows = []
        main_groups: set[int] = set()
        for _, row in group_df.iterrows():
            conc = row.get(self.solubility_column)
            if conc is None or pd.isna(conc) or conc <= 0:
                continue
            solvent_groups, solvent_fracs = self._row_solvents(row)
            if not solvent_groups or any(g is None for g in solvent_groups):
                continue
            v_m = self._solvent_molar_volume(row)
            if v_m is None or v_m <= 0:
                continue
            rows.append(
                (
                    float(row[self.temperature_column]),
                    np.log(float(conc)),
                    solvent_groups,
                    solvent_fracs,
                    v_m,
                    bool(row[self.fully_dissolved_column])
                    if self.mask_fully_dissolved
                    else False,
                )
            )
            main_groups |= self._row_solvent_main_groups(solvent_groups)
        return rows, sorted(main_groups)

    def fit(self, train: pd.DataFrame) -> "Unifac":
        """Fit per-solute fusion + interaction parameters from ``train``."""
        self._validate_censoring_flags(train)
        self.solute_parameters_ = {}
        self.solute_fit_diagnostics_ = {}
        self._should_predict = False
        n_solutes = 0
        for solute, group_df in train.groupby(self.solute_smiles_column):
            solute_key = self._canon(solute)
            diagnostic = {
                "status": "unavailable",
                "reason": "missing_solute_rq",
                "optimizer_method": None,
                "optimizer_success": False,
                "optimizer_message": "",
                "nfev": None,
                "objective_sum_squares": None,
                "exact_support_log10_rmse": None,
                "exact_support_count": 0,
                "censored_support_count": 0,
                "lower_bound_violation_log10_rmse": None,
                "lower_bound_handling": "one_sided"
                if self.mask_fully_dissolved
                else "exact",
                "parameters_at_bounds": [],
                "invalid_support_count": None,
                "n_support": 0,
                "n_free_parameters": None,
            }
            self.solute_fit_diagnostics_[solute_key] = diagnostic
            rq = self._solute_rq(solute_key)
            if rq is None:
                logger.warning(
                    "Could not estimate R/Q for solute %s; skipping.", solute_key
                )
                continue

            rows, main_groups = self._prepare_solute_rows(group_df)
            diagnostic["n_support"] = len(rows)
            diagnostic["censored_support_count"] = sum(
                self.mask_fully_dissolved and row[-1] for row in rows
            )
            diagnostic["exact_support_count"] = (
                len(rows) - diagnostic["censored_support_count"]
            )
            if len(rows) < 2:
                diagnostic["reason"] = "insufficient_usable_support"
                logger.warning(
                    "Solute %s has < 2 usable points; skipping fit.", solute_key
                )
                continue

            # If every measurement is at (essentially) one temperature, the fusion term
            # (dH_fus/R)(1/T_m - 1/T) is a single constant: dH_fus and T_m are not
            # separately identifiable and, if fitted, run to their bounds. Collapse it
            # to a single ideal ln(x) offset instead. Such a fit is only valid at that
            # temperature.
            temperatures = [r[0] for r in rows]
            single_temperature = (
                max(temperatures) - min(temperatures) <= self.single_temperature_tol
            )
            if single_temperature:
                logger.warning(
                    "Solute %s: all measurements within %.3g K "
                    "(%.2f-%.2f K); fitting a single ideal ln(x) offset instead of "
                    "dH_fus/T_m. Predictions are only valid at ~%.2f K.",
                    solute_key,
                    self.single_temperature_tol,
                    min(temperatures),
                    max(temperatures),
                    float(np.mean(temperatures)),
                )

            params = Parameters()
            if single_temperature:
                params.add(
                    "ln_x_offset",
                    value=self.ln_x_offset_init,
                    min=self.ln_x_offset_bounds[0],
                    max=self.ln_x_offset_bounds[1],
                )
            else:
                params.add(
                    "dh_fus",
                    value=self.dh_fus_init,
                    min=self.dh_fus_bounds[0],
                    max=self.dh_fus_bounds[1],
                )
                params.add(
                    "t_m",
                    value=self.t_m_init,
                    min=self.t_m_bounds[0],
                    max=self.t_m_bounds[1],
                )
            for main in main_groups:
                params.add(
                    f"a_g{main}",
                    value=self.interaction_init,
                    min=self.interaction_bounds[0],
                    max=self.interaction_bounds[1],
                )

            n_free_parameters = sum(
                parameter.vary and parameter.expr is None
                for parameter in params.values()
            )
            diagnostic["n_free_parameters"] = n_free_parameters
            best_params, best_chisqr, best_diagnostic = None, np.inf, None
            for method in self.optimizers:
                diagnostic.update(
                    status="unavailable",
                    reason="optimizer_failed",
                    optimizer_method=str(method),
                    optimizer_success=False,
                    optimizer_message="",
                    nfev=None,
                    objective_sum_squares=None,
                    exact_support_log10_rmse=None,
                    lower_bound_violation_log10_rmse=None,
                    parameters_at_bounds=[],
                    invalid_support_count=None,
                )
                # MINPACK requires M >= N. This is scientific unavailability,
                # not an optimizer failure or a reason to switch methods.
                if method.lower() == "leastsq" and len(rows) < n_free_parameters:
                    diagnostic["reason"] = "underdetermined_leastsq"
                    diagnostic["optimizer_message"] = (
                        f"{len(rows)} residual rows < {n_free_parameters} free parameters"
                    )
                    continue
                try:
                    self._prepare_numeric_support(rq, rows)
                    result = minimize(
                        self._residual,
                        params,
                        args=(rq, rows, main_groups),
                        method=method,
                    )
                except Exception as exc:
                    diagnostic["reason"] = "optimizer_error"
                    diagnostic["optimizer_message"] = str(exc)
                    logger.debug(
                        "Optimizer %s failed for %s: %s", method, solute_key, exc
                    )
                    continue
                diagnostic.update(
                    self._candidate_diagnostics(result, method, rq, rows, main_groups)
                )
                objective = diagnostic["objective_sum_squares"]
                if diagnostic["status"] == "success" and objective < best_chisqr:
                    best_chisqr = objective
                    best_params = result.params.valuesdict()
                    best_diagnostic = diagnostic.copy()

            if best_params is None:
                logger.warning("Regressed UNIFAC fit failed for solute %s.", solute_key)
                continue
            self.solute_fit_diagnostics_[solute_key] = best_diagnostic

            fusion = (
                {"ln_x_offset": best_params["ln_x_offset"]}
                if single_temperature
                else {"dh_fus": best_params["dh_fus"], "t_m": best_params["t_m"]}
            )
            self.solute_parameters_[solute_key] = {
                **fusion,
                "R": rq[0],
                "Q": rq[1],
                "interactions": {int(m): best_params[f"a_g{m}"] for m in main_groups},
            }
            n_solutes += 1

        self._should_predict = n_solutes > 0
        logger.info(
            "Fit Regressed UNIFAC parameters for %d/%d solutes.",
            n_solutes,
            train[self.solute_smiles_column].nunique(),
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict linear mol/L solubility for the per-measurement rows in ``X``."""
        preds = np.full(len(X), np.nan)
        if not self._should_predict:
            return preds

        for i, (_, row) in enumerate(X.iterrows()):
            solute_key = self._canon(row.get(self.solute_smiles_column))
            fit_params = self.solute_parameters_.get(solute_key)
            if fit_params is None:
                if self.handle_unknown_solutes == "error":
                    raise ValueError(f"No fitted parameters for solute {solute_key}")
                elif self.handle_unknown_solutes == "warn":
                    logger.warning("No fitted parameters for solute %s", solute_key)
                continue

            rq = (fit_params["R"], fit_params["Q"])
            # Interaction keys may be strings after a JSON round-trip.
            interactions = {int(m): a for m, a in fit_params["interactions"].items()}
            solvent_groups, solvent_fracs = self._row_solvents(row)
            # Log (do not fail) when a solvent uses a main group never covered in the
            # fit; its interaction defaults to zero (standard Regressed UNIFAC).
            uncovered = self._row_solvent_main_groups(solvent_groups) - set(
                interactions
            )
            if uncovered:
                logger.debug(
                    "Solute %s row uses uncovered solvent main groups %s "
                    "(interaction defaults to 0).",
                    solute_key,
                    sorted(uncovered),
                )
            gamma = self._gamma_solute(
                rq,
                interactions,
                solvent_groups,
                solvent_fracs,
                row[self.temperature_column],
            )
            if gamma is None or not np.isfinite(gamma) or gamma <= 0:
                continue

            ln_x_ideal = self._ln_x_ideal_from_params(
                fit_params, float(row[self.temperature_column])
            )
            ln_conc = self._ln_conc_from_ln_x(
                float(ln_x_ideal) - np.log(gamma), self._solvent_molar_volume(row)
            )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                conc = np.exp(ln_conc)
            if np.isfinite(conc) and conc > 0:
                preds[i] = conc

        if self.max_solubility is not None:
            preds = np.clip(preds, 0, self.max_solubility)
        return preds
