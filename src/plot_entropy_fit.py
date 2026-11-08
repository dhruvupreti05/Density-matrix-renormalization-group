import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="laughlin_13_entropy_scan.csv")
    parser.add_argument("--entropy-column", type=str, default="entropy_bond_1")
    parser.add_argument("--output", type=str, default="laughlin_13_entropy_fit.png")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    L = df["L_cyl"].to_numpy(dtype=float)
    S = df[args.entropy_column].to_numpy(dtype=float)

    alpha, intercept = np.polyfit(L, S, 1)
    gamma = -intercept
    expected_gamma = 0.5 * np.log(3.0)

    L_fit = np.linspace(L.min(), L.max(), 200)
    S_fit = alpha * L_fit + intercept

    plt.figure(figsize=(6, 4), dpi=300)
    plt.plot(L, S, "o", label="TenPy data")
    plt.plot(L_fit, S_fit, "--", label=fr"fit: $\gamma={gamma:.3f}$")
    plt.axhline(0, linewidth=0.8)

    plt.xlabel(r"$L_{\rm cyl}/\ell_B$")
    plt.ylabel(r"Entanglement entropy $S$")
    plt.title(r"Laughlin $\nu=1/3$: entropy scaling")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output)
    plt.show()

    print()
    print("========== PLOT FIT ==========")
    print(f"alpha = {alpha}")
    print(f"gamma = {gamma}")
    print(f"expected gamma = {expected_gamma}")
    print(f"saved plot to {args.output}")
    print("==============================")
    print()


if __name__ == "__main__":
    main()