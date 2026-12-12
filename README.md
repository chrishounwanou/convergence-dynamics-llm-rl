# Convergence Dynamics of LLM-Augmented Reinforcement Learning

<p align="center">
  <img src="assets/overview.gif" alt="Animated overview of the paper" width="800">
</p>

This repository contains the code that reproduces every figure and table of the paper
*Convergence Dynamics of LLM-Augmented Reinforcement Learning*
(Hounwanou, Eze, Gaba, 2026), the companion of
[arXiv:2608.18008](https://arxiv.org/abs/2608.18008).

All experiments are exact computations on small tabular Goal-Augmented MDPs.
They use fixed seeds, no GPU and no LLM API, and the whole set runs in about
ten seconds on a laptop CPU.

![Value error versus greedy suboptimality](extra/figures/decision_quality.png)

*The LLM scoring error shifts the learned values by exactly ‖ε‖∞ (left), but the
greedy policy still becomes optimal for every error size (right).*

## Quick start

```bash
git clone https://github.com/chrishounwanou/convergence-dynamics-llm-rl.git
cd convergence-dynamics-llm-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reproduce.py
```

Each script can also be run on its own, for example `python verify/verify_t1abc.py`.
The notebook `reproduce.ipynb` runs everything and displays the figures.

## What each script produces

| Paper item | Script | Output |
|---|---|---|
| Figure 2 (two-state example, Section 5) | `extra/two_state.py` | `extra/figures/two_state_example.pdf` |
| Figure 4 (value bounds, Section 9.1) | `verify/verify_t1abc.py` | `verify/figures/t1abc_verification.pdf`, `verify/results/t1abc_summary.csv` |
| Figure 5 (decision quality, Section 9.2) | `extra/decision_quality.py` | `extra/figures/decision_quality.pdf`, `extra/results/decision_quality.csv` |
| Figure 6 (policy-gradient quantities, Section 9.3) | `extra/pg_invariance.py` | `extra/figures/pg_invariance.pdf`, `extra/results/pg_invariance.csv` |
| Table 2 and Figure 7 (DoorKey-6x6, Section 10) | `illustrative/doorkey_structural.py` | `illustrative/figures/illustrative_doorkey.pdf`, `illustrative/results/doorkey_table.csv` |

Figures 1 (architecture) and 3 (crossover of the two bounds) are drawn
directly in LaTeX. Every figure is also saved as a PNG next to the PDF.
Figure and section numbers refer to the arXiv version of the paper.

## Checks performed by the scripts

The scripts stop with an error if any of the following fails:

* the shaping identity `Q*_Phi = Q*_0 - Phi` (Lemma 4.1), to 1e-9;
* the bound of Theorem 5.1 at every iteration;
* the equivalence `Q_N + Phi = T_0^N (Q_0 + Phi)` and the loss bound of Proposition 5.5;
* the closed form of the two-state example;
* advantage invariance, the objective shift and TD-residual invariance (Corollary 4.3, Proposition 7.1).

## Repository layout

```
gamdp.py                 shared code: Bellman operators, value iteration,
                         policy evaluation, random GA-MDPs, DoorKey model, bounds
plotstyle.py             common Matplotlib style
reproduce.py             runs all scripts
reproduce.ipynb          same, as a notebook
verify/                  Section 9.1
illustrative/            Section 10
extra/                   Sections 5, 9.2 and 9.3
```

Shaping always uses the potential of the next augmented state,
`gamma * Phi(s', g') - Phi(s, g)`, as in the paper (Remark 3.2).

## Requirements

Python 3.10 or later, NumPy and Matplotlib (see `requirements.txt`).

## Citation

If you use this code, please cite the paper and its companion:

```bibtex
@article{hounwanou2026convergence,
  author  = {Christophe D. Hounwanou and John Emeka Eze and Ya\'e U. Gaba},
  title   = {Convergence Dynamics of {LLM}-Augmented Reinforcement Learning},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}

@article{hounwanou2026policyinvariance,
  author  = {Christophe D. Hounwanou and John Emeka Eze and Ya\'e U. Gaba},
  title   = {Policy-Invariant Reward Shaping from {LLM} Feedback: A Framework for Hybrid {RL} Agents},
  journal = {arXiv preprint arXiv:2608.18008},
  year    = {2026}
}
```

## License

Released under the MIT License (see `LICENSE`).
