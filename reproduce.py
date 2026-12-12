"""Regenerate every figure and table of the paper.

Usage:  python reproduce.py
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "verify/verify_t1abc.py",
    "illustrative/doorkey_structural.py",
    "extra/two_state.py",
    "extra/decision_quality.py",
    "extra/pg_invariance.py",
]


def main():
    t_all = time.time()
    for script in SCRIPTS:
        print(f"\n=== {script}")
        t0 = time.time()
        subprocess.run([sys.executable, os.path.join(HERE, script)], check=True)
        print(f"--- done in {time.time() - t0:.1f} s")
    print(f"\nAll scripts finished in {time.time() - t_all:.1f} s.")


if __name__ == "__main__":
    main()
