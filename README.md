## Convergence Dynamics of LLM-Augmented Reinforcement Learning

This repository contains the code that reproduces every figure and table of the paper Convergence Dynamics of LLM-Augmented Reinforcement Learning (submitted for review).

All experiments are exact computations on small tabular Goal-Augmented MDPs. They use fixed seeds, no GPU and no LLM API, and the whole set runs in about ten seconds on a laptop CPU.

Value error versus greedy suboptimality

The LLM scoring error shifts the learned values by exactly ‖ε‖∞ (left), but the greedy policy still becomes optimal for every error size (right).

### Quick start
bash
cd convergence-dynamics-llm-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reproduce.py

Each script can also be run on its own, for example python verify/verify_t1abc.py. The notebook reproduce.ipynb runs everything and displays the figures.

### What each script produces
Paper item	Script	Output
Two-state example	extra/two_state.py	extra/figures/two_state_example.pdf
Value bounds	verify/verify_t1abc.py	verify/figures/t1abc_verification.pdf, verify/results/t1abc_summary.csv
Decision quality	extra/decision_quality.py	extra/figures/decision_quality.pdf, extra/results/decision_quality.csv
Policy-gradient quantities	extra/pg_invariance.py	extra/figures/pg_invariance.pdf, extra/results/pg_invariance.csv
DoorKey-6x6 table and figure	illustrative/doorkey_structural.py	illustrative/figures/illustrative_doorkey.pdf, illustrative/results/doorkey_table.csv

The architecture figure and the crossover figure are drawn directly in LaTeX. Every figure is also saved as a PNG next to the PDF.

### Checks performed by the scripts

The scripts stop with an error if any of the following fails:

the shaping identity Q*_Phi = Q*_0 - Phi, to 1e-9;
the generic bound at every iteration;
the equivalence Q_N + Phi = T_0^N (Q_0 + Phi) and the greedy-loss bound;
the closed form of the two-state example;
advantage invariance, the objective shift and TD-residual invariance.

### Repository layout
gamdp.py                 shared code: Bellman operators, value iteration,
                         policy evaluation, random GA-MDPs, DoorKey model, bounds
plotstyle.py             common Matplotlib style
reproduce.py             runs all scripts
reproduce.ipynb          same, as a notebook
verify/                  value bounds
illustrative/            DoorKey-6x6 model
extra/                   two-state example, decision quality, policy gradients

Shaping always uses the potential of the next augmented state, gamma * Phi(s', g') - Phi(s, g), as in the paper.

### Requirements

Python 3.10 or later, NumPy and Matplotlib (see requirements.txt).

License

Released under the MIT License (see LICENSE).
