"""Section 5.3: the two-state example.

x1 -> x2 -> x2, one action, R = 0, Phi* = 0, eps(x1) = -B, eps(x2) = +B, Q0 = 0.
Closed form: Q_N(x1) = B (1 + gamma^N), Q_N(x2) = -B (1 - gamma^N).

Output: extra/figures/two_state_example.pdf
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gamdp import value_iteration, t1a_bound  # noqa: E402
from plotstyle import setup, COLORS  # noqa: E402

GAMMA = 0.9
B = 1.0
N_ITER = 60


def main():
    R = np.zeros((2, 1))
    nxt = np.array([[1], [1]])
    phi_llm = np.array([-B, B])           # Phi* = 0, so Phi_LLM = eps
    errs, q1, q2 = np.zeros(N_ITER), np.zeros(N_ITER), np.zeros(N_ITER)

    def rec(N, Q):
        errs[N - 1] = np.max(np.abs(Q))   # Q*_star = 0
        q1[N - 1], q2[N - 1] = Q[0, 0], Q[1, 0]

    value_iteration(R, nxt, GAMMA, Phi=phi_llm, n_iter=N_ITER, record=rec)
    N = np.arange(1, N_ITER + 1)
    assert np.allclose(q1, B * (1 + GAMMA ** N)) and np.allclose(q2, -B * (1 - GAMMA ** N))
    assert np.allclose(errs, B * (1 + GAMMA ** N))     # Corollary 5.3 upper bound attained (D0 = B)

    plt = setup()
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.plot(N, errs, "o-", ms=2.5, color=COLORS[0],
            label="$\\|Q_N - Q^\\star_\\star\\|_\\infty = B(1+\\gamma^N)$")
    ax.plot(N, t1a_bound(N, GAMMA, 0.0, B), "--", color=COLORS[3],
            label="Thm. 5.1: $(1+\\gamma)B/(1-\\gamma)$")
    ax.axhline((1 + GAMMA) * B, color=COLORS[1], ls="-.", lw=1,
               label="one-step gap $(1+\\gamma)B$ (Thm. 5.2a)")
    ax.axhline(B, color="k", ls=":", lw=1, label="limit $\\|\\varepsilon\\|_\\infty = B$ (Thm. 5.2b)")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 25)
    ax.set_xlabel("iteration $N$")
    ax.set_ylabel("error (with $B = 1$, $\\gamma = 0.9$)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "two_state_example.pdf"))
    fig.savefig(os.path.join(HERE, "figures", "two_state_example.png"), dpi=150)
    print(f"two-state example: max error {errs.max():.3f} at N=1, error at N={N_ITER}: {errs[-1]:.4f}, "
          f"Thm 5.1 constant {(1 + GAMMA) * B / (1 - GAMMA):.1f}")


if __name__ == "__main__":
    main()
