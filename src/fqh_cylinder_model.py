import numpy as np

from tenpy.models.model import CouplingMPOModel
from tenpy.networks.site import FermionSite


def fermion_sort_sign(items):
    """
    Sort fermionic operators by position and return the sign from the permutation.

    items is a list of (position, op_name), in the physical operator order.
    Since every operator here is fermionic, each swap contributes a minus sign.
    """
    indexed = list(enumerate(items))

    inversions = 0
    for i in range(len(indexed)):
        for j in range(i + 1, len(indexed)):
            pos_i = indexed[i][1][0]
            pos_j = indexed[j][1][0]
            if pos_i > pos_j:
                inversions += 1

    sorted_items = sorted(items, key=lambda x: x[0])
    sign = -1.0 if inversions % 2 else 1.0
    return sign, sorted_items


class FQHCylinderV1Model(CouplingMPOModel):
    """
    First-pass TenPy model for the fermionic Laughlin nu=1/3 cylinder orbital chain.

    Hamiltonian term:

        H = sum_n sum_{k >= |m|} V_km c^dag_{n+m} c^dag_{n+k} c_{n+m+k} c_n + h.c.

    with

        V_km ~ (k^2 - m^2) exp[-0.5 * (2*pi*lB/L_cyl)^2 * (k^2 + m^2)]

    This version explicitly tracks the fermionic sign caused by sorting operators
    into spatial order.
    """

    def init_sites(self, model_params):
        conserve = model_params.get("conserve", "N")
        return FermionSite(conserve=conserve)

    def init_terms(self, model_params):
        L_cyl = float(model_params.get("L_cyl", 12.0))
        lB = float(model_params.get("lB", 1.0))
        max_k = int(model_params.get("max_k", 6))
        max_m = int(model_params.get("max_m", 6))
        strength_scale = float(model_params.get("strength_scale", 1.0))
        min_abs_strength = float(model_params.get("min_abs_strength", 1.0e-12))

        alpha = 2.0 * np.pi * lB / L_cyl

        for m in range(-max_m, max_m + 1):
            for k in range(abs(m) + 1, max_k + 1):
                V_km = strength_scale * (k * k - m * m) * np.exp(
                    -0.5 * alpha * alpha * (k * k + m * m)
                )

                if abs(V_km) < min_abs_strength:
                    continue

                # Physical operator order from the paper:
                # c^dag_{n+m} c^dag_{n+k} c_{n+m+k} c_n
                physical_order = [
                    (m, "Cd"),
                    (k, "Cd"),
                    (m + k, "C"),
                    (0, "C"),
                ]

                # Skip coincident operators. The coefficient is zero for k=|m|,
                # but this guard keeps the MPO clean.
                if len(set(pos for pos, op in physical_order)) != 4:
                    continue

                sign, spatial_order = fermion_sort_sign(physical_order)

                min_pos = min(pos for pos, op in spatial_order)
                shifted = [(pos - min_pos, op) for pos, op in spatial_order]

                ops = [(op, [pos], 0) for pos, op in shifted]

                self.add_multi_coupling(
                    sign * V_km,
                    ops,
                    op_string=None,
                    plus_hc=True,
                    category="V1_fqh",
                )