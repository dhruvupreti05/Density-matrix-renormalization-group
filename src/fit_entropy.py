import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="laughlin_13_entropy_scan.csv")
    parser.add_argument("--entropy-column", type=str, default="entropy_bond_1")
    parser.add_argument("--max-L", type=float, default=None)
    parser.add_argument("--min-entropy", type=float, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if args.max_L is not None:
        df = df[df["L_cyl"] <= args.max_L]

    if args.min_entropy is not None:
        df = df[df[args.entropy_column] >= args.min_entropy]

    if len(df) < 2:
        raise ValueError("Not enough valid points to fit.")

    L = df["L_cyl"].to_numpy(dtype=float)
    S = df[args.entropy_column].to_numpy(dtype=float)

    slope, intercept = np.polyfit(L, S, 1)

    alpha = slope
    gamma = -intercept
    expected_gamma = 0.5 * np.log(3.0)

    print()
    print("========== ENTROPY FIT ==========")
    print(f"csv = {args.csv}")
    print(f"entropy_column = {args.entropy_column}")
    print(f"fit: S(L) = alpha * L - gamma")
    print(f"alpha = {alpha}")
    print(f"gamma = {gamma}")
    print(f"expected_gamma_Laughlin_1_3 = {expected_gamma}")
    print(f"absolute_error = {abs(gamma - expected_gamma)}")
    print("=================================")
    print()

    print("Used points:")
    print(df)


if __name__ == "__main__":
    main()