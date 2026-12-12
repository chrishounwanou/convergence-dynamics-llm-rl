"""Section 10: structural DoorKey-6x6 model with a mock Gaussian LLM potential.

Outputs
  illustrative/figures/illustrative_doorkey.pdf
  illustrative/results/doorkey_table.csv
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gamdp import doorkey_structural, value_iteration, t1c_bound, crossover_sigma  # noqa: E402
from plotstyle import setup, COLORS  # noqa: E402

SEED = 1
GAMMA = 0.95
B = 0.5
N_ITER = 100
N_DRAWS = 5
SIGMAS = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30]


def main():
    rng = np.random.default_rng(SEED)
    R, nxt, n_x, start = doorkey_structural()
    Q0 = value_iteration(R, nxt, GAMMA)          # Q*_0
    V0 = Q0.max(axis=1)
    phi_star = V0                                # oracle potential Phi* = V*_0
    Q_star = Q0 - phi_star[:, None]              # Lemma 4.1: optimal advantages
    assert V0[start] > 0, "goal must be reachable from the start state"
    s_dag = crossover_sigma(B, n_x)

    rows, curves_by_sigma = [], {}
    for sigma in SIGMAS:
        curves, sups, stds, finals = [], [], [], []
        for _ in range(N_DRAWS):
            eps = np.clip(rng.normal(0.0, sigma, size=n_x), -B, B)
            errs = np.zeros(N_ITER)

            def rec(N, Q):
                errs[N - 1] = np.max(np.abs(Q - Q_star))

            value_iteration(R, nxt, GAMMA, Phi=phi_star + eps, n_iter=N_ITER, record=rec)
            curves.append(errs)
            sups.append(np.max(np.abs(eps)))
            stds.append(np.std(eps))
            finals.append(errs[-1])
        curves_by_sigma[sigma] = np.array(curves)
        sig_hat, B_hat, final = np.mean(stds), np.mean(sups), np.mean(finals)
        pred = t1c_bound(sig_hat, n_x)
        rows.append({
            "sigma": sigma, "sigma_hat": sig_hat, "B_hat_realized": B_hat,
            "final_error": final, "rel_diff_final_vs_B_hat": abs(final - B_hat) / B_hat,
            "t1c_bound": pred, "a_priori_B": B,
            "tighter_a_priori": "Thm 6.1" if pred < B else "B",
            "clip_saturated": bool(B_hat >= B - 1e-9),
        })

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "doorkey_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---------------- figure ----------------
    plt = setup()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    N = np.arange(1, N_ITER + 1)
    for c, sigma in zip(COLORS, SIGMAS):
        cur = curves_by_sigma[sigma]
        ax1.plot(N, cur.mean(axis=0), color=c, label=f"$\\sigma={sigma}$")
        ax1.axhline(np.mean([r["B_hat_realized"] for r in rows if r["sigma"] == sigma]),
                    color=c, ls=":", lw=0.8)
    ax1.set_yscale("log")
    ax1.set_xlabel("iteration $N$")
    ax1.set_ylabel("$\\|Q_N - Q^\\star_\\star\\|_\\infty$")
    ax1.set_title("(a) shaped value iteration")
    ax1.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7)

    sig = np.array([r["sigma"] for r in rows])
    ax2.plot(sig, [r["final_error"] for r in rows], "o-", color=COLORS[0], label="final error $N=100$")
    ax2.plot(sig, [r["B_hat_realized"] for r in rows], "s:", color=COLORS[3], ms=4,
             label="realized $\\|\\varepsilon\\|_\\infty$ (Thm. 5.2)")
    ax2.plot(sig, [r["t1c_bound"] for r in rows], "^--", color=COLORS[1], ms=4,
             label="$\\hat\\sigma\\sqrt{2\\log(2|\\mathcal{X}|)}$ (Thm. 6.1)")
    ax2.axhline(B, color="k", lw=0.9, label="a priori bound $B$")
    ax2.axvline(s_dag, color="gray", ls="--", lw=0.8)
    ax2.text(s_dag * 1.05, 0.045, f"$\\sigma^\\dagger\\approx{s_dag:.3f}$", fontsize=8, color="gray")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("noise scale $\\sigma$")
    ax2.set_title("(b) asymptotic bias and bounds")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "illustrative_doorkey.pdf"))
    fig.savefig(os.path.join(HERE, "figures", "illustrative_doorkey.png"), dpi=150)

    print(f"|X| = {n_x}, gamma = {GAMMA}, B = {B}, sigma_dagger = {s_dag:.4f}, V*(start) = {V0[start]:.4f}")
    for r in rows:
        print(f"sigma={r['sigma']:.2f} sig_hat={r['sigma_hat']:.3f} B_hat={r['B_hat_realized']:.3f} "
              f"final={r['final_error']:.3f} (rel {100 * r['rel_diff_final_vs_B_hat']:.2f}%) "
              f"T1c={r['t1c_bound']:.3f} tighter={r['tighter_a_priori']}")


if __name__ == "__main__":
    main()
