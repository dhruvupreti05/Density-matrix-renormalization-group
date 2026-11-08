import csv
import argparse

from run_laughlin_13 import run_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="100")
    parser.add_argument("--output", type=str, default="laughlin_13_entropy_scan.csv")
    args = parser.parse_args()

    scan_params = [
        {"L_cyl": 8.0,  "chi_max": 128, "max_sweeps": 60,  "max_k": 6, "max_m": 6},
        {"L_cyl": 10.0, "chi_max": 128, "max_sweeps": 60,  "max_k": 6, "max_m": 6},
        {"L_cyl": 12.0, "chi_max": 128, "max_sweeps": 60,  "max_k": 6, "max_m": 6},
        {"L_cyl": 13.0, "chi_max": 256, "max_sweeps": 100, "max_k": 8, "max_m": 8},
        {"L_cyl": 14.0, "chi_max": 256, "max_sweeps": 100, "max_k": 8, "max_m": 8},
    ]

    rows = []

    for params in scan_params:
        L_cyl = params["L_cyl"]

        info, psi, model = run_one(
            L_cyl=L_cyl,
            root_pattern=args.root,
            chi_max=params["chi_max"],
            max_sweeps=params["max_sweeps"],
            max_k=params["max_k"],
            max_m=params["max_m"],
        )

        entropies = psi.entanglement_entropy()

        row = {
            "L_cyl": L_cyl,
            "energy": float(info["E"]),
            "mean_entropy": float(sum(entropies) / len(entropies)),
            "entropy_bond_0": float(entropies[0]),
            "entropy_bond_1": float(entropies[1]),
            "entropy_bond_2": float(entropies[2]),
            "chi_max": params["chi_max"],
            "max_sweeps": params["max_sweeps"],
            "max_k": params["max_k"],
            "max_m": params["max_m"],
        }

        rows.append(row)

    fieldnames = [
        "L_cyl",
        "energy",
        "mean_entropy",
        "entropy_bond_0",
        "entropy_bond_1",
        "entropy_bond_2",
        "chi_max",
        "max_sweeps",
        "max_k",
        "max_m",
    ]

    with open(args.output, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print(f"Saved scan to {args.output}")


if __name__ == "__main__":
    main()