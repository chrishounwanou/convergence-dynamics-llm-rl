"""Section 9.2: decision quality along shaped value iteration (Proposition 5.5).

For a random GA-MDP and LLM errors of increasing size, we track
  (a) the value error ||Q_N - Q*_star||, which plateaus at ||eps||;
  (b) the suboptimality ||V*_0 - V^{pi_N}_0|| of the greedy policy pi_N,
      which goes to zero for every B, with the bound 2 gamma^N D0 / (1 - gamma).
We also check the equivalence Q_N + Phi_LLM = T_0^N (Q0 + Phi_LLM)
(shaped iteration = unshaped iteration from a shifted initialization).

Outputs
  extra/figures/decision_quality.pdf
  extra/results/decision_quality.csv
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gamdp import (random_gamdp, value_iteration, bellman_opt, greedy,  # noqa: E402
                   evaluate_deterministic)
from plotstyle import setup, COLORS  # noqa: E402

SEED = 2
N_S, N_A, N_G = 30, 4, 3
GAMMA = 0.9
N_ITER = 120
B_GRID = [0.0, 0.5, 2.0, 8.0]
N_DRAWS = 5


def main():
    rng = np.random.default_rng(SEED)
    R, nxt, n_x = random_gamdp(N_S, N_A, N_G, rng)
    phi_star = rng.uniform(0.0, 1.0, size=n_x)
    Q0u = value_iteration(R, nxt, GAMMA)
    V0u = Q0u.max(axis=1)
    Q_star = Q0u - phi_star[:, None]
    # action gap Delta of Q*_0
    gaps = V0u[:, None] - Q0u
    Delta = np.min(gaps[gaps > 1e-9]) if np.any(gaps > 1e-9) else np.inf

    val_err, subopt, rows = {}, {}, []
    max_equiv = 0.0
    for B in B_GRID:
        ve, so = [], []
        for _ in range(N_DRAWS):
            eps = rng.uniform(-B, B, size=n_x)
            phi = phi_star + eps
            Q = np.zeros_like(R)
            Qu = Q + phi[:, None]                      # unshaped iterate from Q0 + Phi
            e1, e2 = np.zeros(N_ITER), np.zeros(N_ITER)
            first_opt = None
            Q_llm_fix = Q0u - phi[:, None]
            D0 = np.max(np.abs(Q - Q_llm_fix))
            for N in range(1, N_ITER + 1):
                Q = bellman_opt(Q, R, nxt, GAMMA, phi)
                Qu = bellman_opt(Qu, R, nxt, GAMMA)
                max_equiv = max(max_equiv, np.max(np.abs(Q + phi[:, None] - Qu)))
                e1[N - 1] = np.max(np.abs(Q - Q_star))
                pi = greedy(Q)
                e2[N - 1] = np.max(V0u - evaluate_deterministic(R, nxt, GAMMA, pi))
                assert e2[N - 1] <= 2 * GAMMA ** N * D0 / (1 - GAMMA) + 1e-9, "Prop 5.5(b) violated"
                if first_opt is None and e2[N - 1] < 1e-9:
                    first_opt = N
            ve.append(e1)
            so.append(e2)
            rows.append({"B": B, "realized_sup_eps": np.max(np.abs(eps)), "D0": D0,
                         "first_N_greedy_optimal": first_opt,
                         "prop55a_threshold": np.log(2 * D0 / Delta) / np.log(1 / GAMMA)})
        val_err[B], subopt[B] = np.array(ve), np.array(so)
    assert max_equiv < 1e-9, "shaped/unshaped equivalence violated"

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "decision_quality.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    plt = setup()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    N = np.arange(1, N_ITER + 1)
    for c, B in zip(COLORS, B_GRID):
        ax1.plot(N, val_err[B].mean(axis=0), color=c, label=f"$B={B}$")
        so = subopt[B].mean(axis=0)
        so = np.where(so > 1e-12, so, np.nan)
        ax2.plot(N, so, color=c, label=f"$B={B}$")
    ax1.set_yscale("log")
    ax1.set_title("(a) value error $\\|Q_N - Q^\\star_\\star\\|_\\infty$")
    ax1.set_xlabel("iteration $N$")
    ax2.set_yscale("log")
    ax2.set_title("(b) greedy suboptimality $\\|V^\\star_0 - V^{\\pi_N}_0\\|_\\infty$")
    ax2.set_xlabel("iteration $N$")
    ax1.legend(frameon=False, loc="lower left", ncol=2)
    ax2.legend(frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "decision_quality.pdf"))
    fig.savefig(os.path.join(HERE, "figures", "decision_quality.png"), dpi=150)

    print(f"|X| = {n_x}, gamma = {GAMMA}, action gap Delta = {Delta:.4f}, "
          f"max |Q_N + Phi - T0^N(Q0+Phi)| = {max_equiv:.1e}")
    for B in B_GRID:
        fo = [r["first_N_greedy_optimal"] for r in rows if r["B"] == B]
        th = [r["prop55a_threshold"] for r in rows if r["B"] == B]
        print(f"B={B:<4} final value error={val_err[B][:, -1].mean():.3f}  "
              f"first N with optimal greedy policy={fo}  Prop 5.5(a) guarantee N>{np.max(th):.1f}")


if __name__ == "__main__":
    main()
