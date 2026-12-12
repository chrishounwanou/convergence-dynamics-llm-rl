"""Section 9.3: policy-gradient quantities under potential-based LLM shaping.

Checks (exact, on a random GA-MDP with a random stochastic policy):
  * advantage invariance A^pi_Phi = A^pi_0 (Corollary 4.3c);
  * objective shift J_Phi = J_0 - E[Phi(x0)] (Corollary 4.3d);
  * TD-residual invariance with the exact critic (Proposition 7.1).
Figure:
  (a) advantage error caused by noise of scale sigma entering through a
      potential (zero) versus the same noise added directly to the reward;
  (b) excess mean-squared error of a linear critic fitted to the
      LLM-shaped target, against sigma^2 (Proposition 7.2).

Outputs
  extra/figures/pg_invariance.pdf
  extra/results/pg_invariance.csv
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gamdp import random_gamdp, policy_evaluation  # noqa: E402
from plotstyle import setup, COLORS  # noqa: E402

SEED = 3
N_S, N_A, N_G = 50, 4, 4
GAMMA = 0.95
D_FEAT = 20
SIGMAS = np.geomspace(1e-3, 1.0, 10)
N_DRAWS = 10


def main():
    rng = np.random.default_rng(SEED)
    R, nxt, n_x = random_gamdp(N_S, N_A, N_G, rng)
    logits = rng.normal(size=(n_x, N_A))
    pi = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    rho0 = np.full(n_x, 1.0 / n_x)

    Q0, V0 = policy_evaluation(R, nxt, GAMMA, pi)
    A0 = Q0 - V0[:, None]

    # ---- exact invariance checks with arbitrary potentials ----
    max_adv, max_J, max_td = 0.0, 0.0, 0.0
    for _ in range(5):
        phi = rng.normal(scale=5.0, size=n_x)
        Qp, Vp = policy_evaluation(R, nxt, GAMMA, pi, Phi=phi)
        max_adv = max(max_adv, np.max(np.abs((Qp - Vp[:, None]) - A0)))
        max_J = max(max_J, abs(rho0 @ Vp - (rho0 @ V0 - rho0 @ phi)))
        # TD residuals on every transition, exact critics
        d0 = R + GAMMA * V0[nxt] - V0[:, None]
        dp = R + GAMMA * phi[nxt] - phi[:, None] + GAMMA * Vp[nxt] - Vp[:, None]
        max_td = max(max_td, np.max(np.abs(dp - d0)))
    assert max_adv < 1e-8 and max_J < 1e-8 and max_td < 1e-8

    # ---- (a) potential noise vs reward noise of the same scale ----
    # ---- (b) linear critic fitted to the LLM-shaped target       ----
    feats = np.c_[np.ones(n_x), rng.normal(size=(n_x, D_FEAT))]
    proj = feats @ np.linalg.pinv(feats)          # least-squares projection (uniform weights)
    rows = []
    adv_pot, adv_rew, mse = [], [], []
    for sigma in SIGMAS:
        ap, ar, m = [], [], []
        for _ in range(N_DRAWS):
            eps = rng.normal(scale=sigma, size=n_x)
            phi_star = V0                         # oracle potential: shaped target V^pi_star = 0
            Qp, Vp = policy_evaluation(R, nxt, GAMMA, pi, Phi=phi_star + eps)
            ap.append(np.max(np.abs((Qp - Vp[:, None]) - A0)))
            eta = rng.normal(scale=sigma, size=R.shape)     # same-scale noise on the reward itself
            Qr, Vr = policy_evaluation(R + eta, nxt, GAMMA, pi)
            ar.append(np.max(np.abs((Qr - Vr[:, None]) - A0)))
            target = Vp                           # = V^pi_0 - Phi* - eps = -eps
            resid = target - proj @ target
            m.append(np.mean(resid ** 2))
        adv_pot.append(np.mean(ap))
        adv_rew.append(np.mean(ar))
        mse.append(np.mean(m))
        rows.append({"sigma": sigma, "adv_error_potential_noise": np.mean(ap),
                     "adv_error_reward_noise": np.mean(ar), "critic_excess_mse": np.mean(m),
                     "sigma_sq": sigma ** 2,
                     "expected_mse": sigma ** 2 * (1 - (D_FEAT + 1) / n_x)})

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "pg_invariance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6g}" for k, v in r.items()})

    plt = setup()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax1.plot(SIGMAS, adv_rew, "o-", ms=3, color=COLORS[3], label="noise added to the reward")
    ax1.plot(SIGMAS, np.maximum(adv_pot, 1e-16), "s-", ms=3, color=COLORS[0],
             label="noise through the potential")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("noise scale $\\sigma$")
    ax1.set_title("(a) advantage error $\\|A^\\pi - A^\\pi_0\\|_\\infty$")
    ax1.legend(frameon=False, loc="center right")
    ax2.plot(SIGMAS, mse, "o-", ms=3, color=COLORS[0], label="excess MSE of linear critic")
    ax2.plot(SIGMAS, SIGMAS ** 2, "k--", lw=0.9, label="$\\sigma^2$ (Prop. 7.2)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("noise scale $\\sigma$")
    ax2.set_title("(b) critic fitting cost of the LLM error")
    ax2.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "pg_invariance.pdf"))
    fig.savefig(os.path.join(HERE, "figures", "pg_invariance.png"), dpi=150)

    print(f"|X| = {n_x}, gamma = {GAMMA}: max advantage diff {max_adv:.1e}, "
          f"objective shift residual {max_J:.1e}, TD residual diff {max_td:.1e}")
    for r in rows[::3]:
        print(f"sigma={r['sigma']:.3g} adv(pot)={r['adv_error_potential_noise']:.1e} "
              f"adv(rew)={r['adv_error_reward_noise']:.3g} critic MSE={r['critic_excess_mse']:.3g} "
              f"(sigma^2={r['sigma_sq']:.3g})")


if __name__ == "__main__":
    main()
