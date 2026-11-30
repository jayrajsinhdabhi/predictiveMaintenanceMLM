"""Run every step in order.

Each step prints its results and writes a CSV to maintenance_results/.
Usage: py run_all.py
"""
import cmapss_baseline
import cmapss_classify
import cmapss_leadtime
import predictive_maintenance
import rule_baseline

STEPS = [
    ("AI4I: three ML models (course script)", predictive_maintenance.main),
    ("AI4I: physics-rule baseline", rule_baseline.main),
    ("C-MAPSS: remaining-life regression", cmapss_baseline.main),
    ("C-MAPSS: fail within 30 cycles", cmapss_classify.main),
    ("C-MAPSS: lead time and early alerts", cmapss_leadtime.main),
]

ATTEMPTS = 3


def run_with_retry(title, run):
    """On Windows, a PNG save occasionally fails with a transient OSError (Errno 22)
    that does not reproduce when the step runs alone. Retrying the step fixes it."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            run()
            return
        except OSError as error:
            if attempt == ATTEMPTS:
                raise
            print(f"\n[{title}] file error on attempt {attempt}: {error}. Retrying...\n")


if __name__ == "__main__":
    for title, run in STEPS:
        print("=" * 72)
        print(title)
        print("=" * 72)
        run_with_retry(title, run)
        print()
