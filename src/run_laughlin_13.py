import argparse
import warnings
import numpy as np

from tenpy.algorithms import dmrg
from tenpy.networks.mps import MPS

from fqh_cylinder_model import FQHCylinderV1Model

warnings.filterwarnings("ignore", message="unit_cell_width is a new argument for MPS and similar classes.*")
warnings.filterwarnings("ignore", message="H is zero in the given block, nothing to diagonalize.*")


def product_state_from_root(root_pattern, unit_cell_length):
    """
    Repeats a root occupation pattern until it fills the TenPy infinite-MPS unit cell.
    For nu = 1/3 Laughlin, use root_pattern = "100", "010", or "001".
    """
    if unit_cell_length % len(root_pattern) != 0:
        raise ValueError("unit_cell_length must be a multiple of len(root_pattern).")

    repeated = root_pattern * (unit_cell_length // len(root_pattern))
    return ["full" if char == "1" else "empty" for char in repeated]


def run_one(L_cyl, root_pattern, chi_max, max_sweeps, max_k, max_m):
    """
    Runs one iDMRG calculation for a fixed cylinder circumference.
    """
    unit_cell_length = len(root_pattern)

    model_params = {
        "L": unit_cell_length,
        "bc_MPS": "infinite",
        "bc_x": "periodic",
        "conserve": "N",
        "L_cyl": L_cyl,
        "lB": 1.0,
        "max_k": max_k,
        "max_m": max_m,
        "strength_scale": 1.0,
    }

    model = FQHCylinderV1Model(model_params)

    product_state = product_state_from_root(root_pattern, unit_cell_length)
    psi = MPS.from_product_state(model.lat.mps_sites(), product_state, bc=model.lat.bc_MPS, unit_cell_width=unit_cell_length)

    dmrg_params = {
        "mixer": True,
        "max_sweeps": max_sweeps,
        "trunc_params": {
            "chi_max": chi_max,
            "svd_min": 1.0e-10,
        },
        "combine": True,
    }

    info = dmrg.run(psi, model, dmrg_params)

    entropies = psi.entanglement_entropy()
    entropy_mean = float(np.mean(entropies))
    entropy_by_bond = [float(x) for x in entropies]

    print()
    print("========== RESULT ==========")
    print(f"L_cyl = {L_cyl}")
    print(f"root_pattern = {root_pattern}")
    print(f"energy = {info['E']}")
    print(f"mean_entanglement_entropy = {entropy_mean}")
    print(f"entanglement_entropy_by_bond = {entropy_by_bond}")
    print("============================")
    print()

    return info, psi, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L-cyl", type=float, default=12.0)
    parser.add_argument("--root", type=str, default="100")
    parser.add_argument("--chi-max", type=int, default=128)
    parser.add_argument("--max-sweeps", type=int, default=20)
    parser.add_argument("--max-k", type=int, default=6)
    parser.add_argument("--max-m", type=int, default=6)
    args = parser.parse_args()

    run_one(args.L_cyl, args.root, args.chi_max, args.max_sweeps, args.max_k, args.max_m)


if __name__ == "__main__":
    main()