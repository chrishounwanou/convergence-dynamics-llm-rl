"""Section 9: exact verification of Theorems 5.1, 5.2 and 6.1 on a toy GA-MDP.

Outputs
  verify/figures/t1abc_verification.pdf
  verify/results/t1abc_summary.csv
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gamdp import random_gamdp, value_iteration, t1a_bound, t1c_bound  # noqa: E402
from plotstyle import setup, COLORS  # noqa: E402

SEED = 0
N_S, N_A, N_G = 5, 3, 2
GAMMA = 0.9
N_ITER = 80
B_GRID = [0.1, 0.5, 1.0, 2.0]
N_DRAWS = 10


def draw_error(regime, B, n_x, rng):
    eps = rng.uniform(-B, B, size=n_x)
    if regime == "adversarial":
        i, j = rng.choice(n_x, size=2, replace=False)
        eps[i], eps[j] = -B, B
    return eps


def main():
    rng = np.random.default_rng(SEED)
    R, nxt, n_x = random_gamdp(N_S, N_A, N_G, rng)
    phi_star = rng.uniform(0.0, 1.0, size=n_x)

    Q0_unshaped = value_iteration(R, nxt, GAMMA)                 # Q*_0
    Q_star = Q0_unshaped - phi_star[:, None]                      # Lemma 4.1
    # Check Lemma 4.1 directly for the reference potential.
    assert np.max(np.abs(value_iteration(R, nxt, GAMMA, Phi=phi_star) - Q_star)) < 1e-9

    results = {}
    rows = []
    max_identity_residual = 0.0
    for regime in ["adversarial", "distributional"]:
        for B in B_GRID:
            curves, realized = [], []
            for _ in range(N_DRAWS):
                eps = draw_error(regime, B, n_x, rng)
                phi_llm = phi_star + eps
                errs = np.zeros(N_ITER)

                def rec(N, Q):
                    errs[N - 1] = np.max(np.abs(Q - Q_star))

                value_iteration(R, nxt, GAMMA, Phi=phi_llm, n_iter=N_ITER, record=rec)
                # Theorem 5.1 must hold at every iterate.
                bound = t1a_bound(np.arange(1, N_ITER + 1), GAMMA, np.max(np.abs(Q_star)), B)
                assert np.all(errs <= bound + 1e-12), "Theorem 5.1 violated"
                # Lemma 4.1 / Theorem 5.2(b): fixed point equals Q*_0 - Phi_LLM.
                Q_fix = value_iteration(R, nxt, GAMMA, Phi=phi_llm)
                res = np.max(np.abs(Q_fix - (Q0_unshaped - phi_llm[:, None])))
                max_identity_residual = max(max_identity_residual, res)
                assert res < 1e-9, "shaping identity violated"
                curves.append(errs)
                realized.append(np.max(np.abs(eps)))
            curves = np.array(curves)
            results[(regime, B)] = (curves, np.array(realized))
            rows.append({
                "regime": regime, "B": B,
                "mean_final_error": curves[:, -1].mean(),
                "mean_realized_sup_eps": np.mean(realized),
                "max_abs_final_minus_realized": np.max(np.abs(curves[:, -1] - np.array(realized))),
                "t1a_asymptote": (1 + GAMMA) * B / (1 - GAMMA),
                "t1c_value_sigma_B_over_sqrt3": t1c_bound(B / np.sqrt(3), n_x),
            })

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "t1abc_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---------------- figure ----------------
    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    N = np.arange(1, N_ITER + 1)
    for ax, regime, title in zip(axes, ["adversarial", "distributional"],
                                 ["(a) adversarial: $\\|\\varepsilon\\|_\\infty = B$",
                                  "(b) distributional: i.i.d. uniform on $[-B,B]$"]):
        for c, B in zip(COLORS, B_GRID):
            curves, _ = results[(regime, B)]
            ax.plot(N, curves.mean(axis=0), color=c, label=f"$B={B}$")
            ax.fill_between(N, curves.min(axis=0), curves.max(axis=0), color=c, alpha=0.18, lw=0)
            ax.plot(N, t1a_bound(N, GAMMA, np.max(np.abs(Q_star)), B), color=c, ls="--", lw=0.9)
            ax.axhline(B, color=c, ls=":", lw=1.0)
            if regime == "distributional":
                ax.axhline(t1c_bound(B / np.sqrt(3), n_x), color=c, ls="-.", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("iteration $N$")
        ax.set_title(title)
    axes[0].set_ylabel("$\\|Q_N - Q^\\star_\\star\\|_\\infty$")
    handles = [plt.Line2D([], [], color=c, label=f"$B={B}$") for c, B in zip(COLORS, B_GRID)]
    handles += [plt.Line2D([], [], color="k", ls="--", lw=0.9, label="Thm. 5.1 bound"),
                plt.Line2D([], [], color="k", ls=":", label="Thm. 5.2 asymptote $B$"),
                plt.Line2D([], [], color="k", ls="-.", lw=0.8, label="Thm. 6.1, $\\sigma=B/\\sqrt{3}$")]
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "t1abc_verification.pdf"))
    fig.savefig(os.path.join(HERE, "figures", "t1abc_verification.png"), dpi=150)

    print(f"|X| = {n_x}, gamma = {GAMMA}, looseness factor (1+g)/(1-g) = {(1 + GAMMA) / (1 - GAMMA):.1f}")
    print(f"max shaping-identity residual = {max_identity_residual:.2e}")
    for r in rows:
        print(f"{r['regime']:>14s} B={r['B']:<4} final={r['mean_final_error']:.4f} "
              f"realized={r['mean_realized_sup_eps']:.4f} |diff|max={r['max_abs_final_minus_realized']:.1e}")


if __name__ == "__main__":
    main()
