"""Run every step in order.

Each step prints its results and writes a CSV to maintenance_results/.
Usage: py run_all.py
"""
import cmapss_baseline
import cmapss_classify
import cmapss_improved
import cmapss_leadtime
import make_figures

STEPS = [
    ("C-MAPSS: remaining-life regression (RMSE)", cmapss_baseline.main),
    ("C-MAPSS: fail within 30 cycles (random forest vs logistic regression)", cmapss_classify.main),
    ("C-MAPSS: lead time and early alerts", cmapss_leadtime.main),
    ("C-MAPSS: improved model (both datasets, tuned alert rule)", cmapss_improved.main),
    ("Report figures", make_figures.main),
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
