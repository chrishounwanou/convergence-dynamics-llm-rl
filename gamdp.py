"""Shared utilities for tabular Goal-Augmented MDPs (GA-MDPs).

An augmented state x = (s, g) is represented by a single integer index.
Transitions are given either as a deterministic successor table
``nxt[x, a]`` (int array) or, for policy evaluation, expanded into a
dense matrix. Rewards are ``R[x, a]`` (expected task reward of the
transition). The shaping term is always evaluated at the next
*augmented* state, gamma * Phi(x') - Phi(x), as in the paper.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------
# Bellman operators
# ---------------------------------------------------------------------

def bellman_opt(Q, R, nxt, gamma, Phi=None):
    """Shaped Bellman optimality operator T_Phi applied to Q.

    (T_Phi Q)(x, a) = R(x, a) + gamma * Phi(x') - Phi(x) + gamma * max_a' Q(x', a'),
    with x' = nxt[x, a] (deterministic transitions).
    """
    V = Q.max(axis=1)
    out = R + gamma * V[nxt]
    if Phi is not None:
        out = out + gamma * Phi[nxt] - Phi[:, None]
    return out


def value_iteration(R, nxt, gamma, Phi=None, Q0=None, n_iter=None, tol=1e-13,
                    max_iter=100_000, record=None):
    """Run shaped value iteration.

    If ``n_iter`` is given, run exactly that many iterations; otherwise run
    until the sup-norm change is below ``tol``. ``record`` is an optional
    callback ``record(N, Q)`` called after every iteration (N starts at 1).
    """
    Q = np.zeros_like(R, dtype=float) if Q0 is None else Q0.astype(float).copy()
    it = 0
    while True:
        Qn = bellman_opt(Q, R, nxt, gamma, Phi)
        it += 1
        if record is not None:
            record(it, Qn)
        delta = np.max(np.abs(Qn - Q))
        Q = Qn
        if n_iter is not None and it >= n_iter:
            break
        if n_iter is None and (delta < tol or it >= max_iter):
            break
    return Q


def policy_evaluation(R, nxt, gamma, pi, Phi=None):
    """Exact Q^pi for a stochastic policy pi[x, a] (rows sum to one)."""
    nX, nA = R.shape
    # Linear system: Q = r_Phi + gamma * P_pi Q, with (P_pi Q)(x,a) = sum_a' pi(a'|x') Q(x',a')
    r = R.copy()
    if Phi is not None:
        r = r + gamma * Phi[nxt] - Phi[:, None]
    n = nX * nA
    M = np.eye(n)
    for x in range(nX):
        for a in range(nA):
            i = x * nA + a
            xp = nxt[x, a]
            M[i, xp * nA:(xp + 1) * nA] -= gamma * pi[xp]
    Q = np.linalg.solve(M, r.reshape(-1)).reshape(nX, nA)
    V = (pi * Q).sum(axis=1)
    return Q, V


def greedy(Q):
    """Deterministic greedy policy (first maximizer), as an index array."""
    return Q.argmax(axis=1)


def evaluate_deterministic(R, nxt, gamma, actions, tol=1e-13):
    """V^pi for a deterministic policy given as an action index per state."""
    nX = R.shape[0]
    idx = np.arange(nX)
    r = R[idx, actions]
    succ = nxt[idx, actions]
    V = np.zeros(nX)
    while True:
        Vn = r + gamma * V[succ]
        if np.max(np.abs(Vn - V)) < tol:
            return Vn
        V = Vn


# ---------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------

def random_gamdp(n_s, n_a, n_g, rng, reward_scale=1.0):
    """Random deterministic GA-MDP on X = S x G.

    The successor of (s, g) under action a is a random augmented state;
    the reward depends on (s, a) only (task reward does not depend on g).
    Returns (R, nxt, n_x).
    """
    n_x = n_s * n_g
    nxt = rng.integers(0, n_x, size=(n_x, n_a))
    R_s = rng.uniform(0.0, reward_scale, size=(n_s, n_a))
    s_of_x = np.arange(n_x) // n_g
    R = R_s[s_of_x]
    return R, nxt, n_x


def doorkey_structural(size=6):
    """Structural tabular model of MiniGrid DoorKey-6x6.

    State = (cell, key held, door open, orientation): 36 * 2 * 2 * 4 = 576.
    Layout (x to the right, y downwards): outer walls, an inner wall at
    column 3 with a locked door at (3, 3), key at (1, 3), goal at (4, 4).
    Actions: 0 left, 1 right, 2 forward, 3 pick up, 4 toggle.
    Reward +1 when entering the goal cell; the goal is absorbing.
    Unreachable configurations (wall cells, etc.) are kept as states that
    stay in place, so that |X| = 576 exactly.
    Returns (R, nxt, n_x, start_index).
    """
    W = size
    wall = np.zeros((W, W), dtype=bool)
    wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = True
    wall[3, :] = True              # inner wall column x = 3 (indexed wall[x, y])
    door = (3, 3)
    wall[door] = False             # door cell handled separately
    key_cell, goal = (1, 3), (4, 4)
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # east, south, west, north

    def idx(x, y, k, d, o):
        return (((x * W + y) * 2 + k) * 2 + d) * 4 + o

    n_x = W * W * 2 * 2 * 4
    n_a = 5
    nxt = np.zeros((n_x, n_a), dtype=int)
    R = np.zeros((n_x, n_a))
    for x in range(W):
        for y in range(W):
            for k in range(2):
                for d in range(2):
                    for o in range(4):
                        i = idx(x, y, k, d, o)
                        if wall[x, y] or (x, y) == door or (x, y) == goal or \
                                (k == 0 and (x, y) == key_cell) or (d == 1 and k == 0):
                            # unreachable or absorbing configurations
                            nxt[i, :] = i
                            continue
                        dx, dy = dirs[o]
                        fx, fy = x + dx, y + dy
                        nxt[i, 0] = idx(x, y, k, d, (o - 1) % 4)
                        nxt[i, 1] = idx(x, y, k, d, (o + 1) % 4)
                        # forward
                        blocked = wall[fx, fy] or ((fx, fy) == door and d == 0) or \
                            ((fx, fy) == key_cell and k == 0)
                        if blocked:
                            nxt[i, 2] = i
                        elif (fx, fy) == door:
                            # step through the open door to the other side
                            nx_ = fx + dx
                            nxt[i, 2] = idx(nx_, fy, k, d, o) if not wall[nx_, fy] else i
                        else:
                            nxt[i, 2] = idx(fx, fy, k, d, o)
                            if (fx, fy) == goal:
                                R[i, 2] = 1.0
                        # pick up key
                        nxt[i, 3] = idx(x, y, 1, d, o) if ((fx, fy) == key_cell and k == 0) else i
                        # toggle door
                        nxt[i, 4] = idx(x, y, k, 1, o) if ((fx, fy) == door and k == 1 and d == 0) else i
    # Goal cell states are absorbing with zero reward (set above via nxt[i,:]=i).
    start = idx(1, 1, 0, 0, 0)
    return R, nxt, n_x, start


# ---------------------------------------------------------------------
# Bounds from the paper
# ---------------------------------------------------------------------

def t1a_bound(N, gamma, init_dist, B):
    """Theorem 5.1: gamma^N * ||Q0 - Q*_star|| + (1 + gamma) B / (1 - gamma)."""
    return gamma ** np.asarray(N) * init_dist + (1 + gamma) * B / (1 - gamma)


def t1c_bound(sigma, n_x, delta=None):
    """Theorem 6.1: sigma * sqrt(2 log(2|X|)) or the high-probability version."""
    if delta is None:
        return sigma * np.sqrt(2 * np.log(2 * n_x))
    return sigma * np.sqrt(2 * np.log(2 * n_x / delta))


def crossover_sigma(B, n_x):
    """Proposition 6.3: sigma_dagger = B / sqrt(2 log(2|X|))."""
    return B / np.sqrt(2 * np.log(2 * n_x))
