"""Run every step in order.

Each step prints its results and writes CSV files to maintenance_results/.
Usage: py run_all.py   (takes about 15 minutes, mostly the five-split robustness test)
"""
import cmapss_baseline
import cmapss_classify
import cmapss_improved
import cmapss_leadtime
import cmapss_splits
import make_figures

# (title, function) pairs, run in this order. Figures read the CSVs written by the steps before them.
STEPS = [
    ("C-MAPSS: remaining-life regression (RMSE)", cmapss_baseline.main),
    ("C-MAPSS: fail within 30 cycles (random forest vs logistic regression)", cmapss_classify.main),
    ("C-MAPSS: lead time and early alerts", cmapss_leadtime.main),
    ("C-MAPSS: improved model (both datasets, tuned alert rule)", cmapss_improved.main),
    ("C-MAPSS: five engine splits", cmapss_splits.main),
    ("Report figures", make_figures.main),
]

ATTEMPTS = 3  # retries for a transient file error seen on Windows when saving PNGs


def run_with_retry(title, run):
    """Run one step. On Windows a PNG save occasionally fails with a transient OSError
    (Errno 22) that does not reproduce when the step runs alone. Retrying fixes it."""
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
