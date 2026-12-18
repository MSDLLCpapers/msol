"""Prepared version-0 UNIFAC arithmetic for the regressed whole-solute group.

Only cold preparation uses a thermo object. Parameter evaluations use thermo's
own scalar routines and reusable buffers, preserving their arithmetic order.
A system owns interaction/temperature work; compositions share that work but
never share mutable mixture buffers. No standard thermo table is modified.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from math import isfinite


@lru_cache(maxsize=1)
def table_identity():
    """Bind worker-local descriptor caches to the installed thermodynamic tables."""
    from thermo import __version__
    from thermo.unifac import UFIP, UFSG

    groups = [
        (key, group.main_group_id, group.R, group.Q, group.smarts)
        for key, group in sorted(UFSG.items())
    ]
    interactions = [
        (key, sorted(values.items())) for key, values in sorted(UFIP.items())
    ]
    payload = json.dumps([__version__, groups, interactions], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class PreparedSystem:
    """An ordered component inventory at one temperature and solute geometry."""

    def __init__(self, rq, solvent_groups, temperature, x_solute, tables):
        from thermo.unifac import UNIFAC

        subgroups, interactions = tables
        chemgroups = [{9001: 1}] + list(solvent_groups)
        # The placeholder composition is used only to construct invariant metadata.
        xs = [x_solute] + [(1.0 - x_solute) / len(solvent_groups)] * len(solvent_groups)
        template = UNIFAC.from_subgroups(
            T=float(temperature),
            xs=xs,
            chemgroups=chemgroups,
            subgroups=subgroups,
            interaction_data=interactions,
            version=0,
        )
        self.template = template
        self.temperature = float(temperature)
        self.x_solute = x_solute
        self.N, self.N_groups = template.N, template.N_groups
        self.Qs, self.vs = template.Qs, template.vs
        self.Thetas_pure = template.Thetas_pure()
        self.cmp_group_idx = template.cmp_group_idx
        self.group_cmp_idx = template.group_cmp_idx
        self.psi_a, self.psi_b, self.psi_c = (
            template.psi_a,
            template.psi_b,
            template.psi_c,
        )
        subgroup_ids = sorted({key for component in chemgroups for key in component})
        self.solute_index = subgroup_ids.index(9001)
        self.main_indices = [
            (i, subgroups[key].main_group_id)
            for i, key in enumerate(subgroup_ids)
            if key != 9001
        ]
        self.interaction_groups = tuple(sorted({main for _, main in self.main_indices}))
        n, g = self.N, self.N_groups
        self.psis = [[0.0] * g for _ in range(g)]
        self.pure_ln_gammas = [[0.0] * n for _ in range(g)]
        self.interaction_values = None
        self.revision = 0
        self.compositions = {}

    def composition(self, fractions):
        fractions = tuple(fractions)
        prepared = self.compositions.get(fractions)
        if prepared is None:
            total = sum(fractions)
            if total <= 0:
                raise ValueError("Solvent mole fractions must have positive total")
            normalized = [fraction / total for fraction in fractions]
            xs = [self.x_solute] + [(1.0 - self.x_solute) * f for f in normalized]
            # No interaction-dependent methods are called on this cold object.
            obj = self.template.to_T_xs(self.temperature, xs)
            prepared = PreparedComposition(
                self, fractions, xs, obj.Thetas(), obj.lngammas_c()
            )
            self.compositions[fractions] = prepared
        return prepared

    def update(self, interactions):
        from thermo.unifac import unifac_lnGammas_subgroups_pure, unifac_psis

        values = tuple(
            float(interactions.get(main, 0.0)) for main in self.interaction_groups
        )
        if values == self.interaction_values:
            return
        solute = self.solute_index
        for i, main in self.main_indices:
            value = float(interactions.get(main, 0.0))
            self.psi_a[solute][i] = value
            self.psi_a[i][solute] = value
        # Invalidate before computing: a failed vector must not expose stale work.
        self.interaction_values = None
        self.revision += 1
        unifac_psis(
            self.temperature,
            self.N_groups,
            0,
            self.psi_a,
            self.psi_b,
            self.psi_c,
            self.psis,
        )
        unifac_lnGammas_subgroups_pure(
            self.N,
            self.N_groups,
            self.Qs,
            self.Thetas_pure,
            self.cmp_group_idx,
            self.group_cmp_idx,
            self.psis,
            self.pure_ln_gammas,
        )
        self.interaction_values = values


class PreparedComposition:
    """Composition-only terms and reusable mixture buffers for one system."""

    def __init__(self, system, fractions, xs, thetas, combinatorial):
        self.system = system
        self.solvent_fractions = fractions
        self.xs = xs
        self.thetas = thetas
        self.combinatorial = combinatorial
        g, n = system.N_groups, system.N
        self.theta_psi_sums = [0.0] * g
        self.theta_psi_inverses = [0.0] * g
        self.group_ln_gammas = [0.0] * g
        self.residual_ln_gammas = [0.0] * n
        self.gammas = [0.0] * n
        self.revision = -1
        self.value = None

    def gamma(self, interactions):
        from thermo.unifac import (
            unifac_gammas,
            unifac_lngammas_r,
            unifac_lnGammas_subgroups,
            unifac_Theta_Psi_sums,
        )

        system = self.system
        system.update(interactions)
        if self.revision == system.revision:
            return self.value
        # A numerical-domain failure remains unavailable, including when retried.
        self.value = None
        self.revision = system.revision
        unifac_Theta_Psi_sums(
            system.N_groups, self.thetas, system.psis, self.theta_psi_sums
        )
        for i in range(system.N_groups):
            self.theta_psi_inverses[i] = 1.0 / self.theta_psi_sums[i]
        unifac_lnGammas_subgroups(
            system.N_groups,
            system.Qs,
            system.psis,
            self.thetas,
            self.theta_psi_sums,
            self.theta_psi_inverses,
            self.group_ln_gammas,
        )
        unifac_lngammas_r(
            system.N,
            system.N_groups,
            system.pure_ln_gammas,
            self.group_ln_gammas,
            system.vs,
            self.residual_ln_gammas,
        )
        unifac_gammas(
            system.N, self.xs, self.residual_ln_gammas, self.combinatorial, self.gammas
        )
        gamma = self.gammas[0]
        if isfinite(gamma) and gamma > 0:
            self.value = float(gamma)
        return self.value
