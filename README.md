# predictiveMaintenanceMLM

Predictive maintenance experiments for the ENGI37926 Engineering Artificial Intelligence group project (Sheridan College).

The project asks whether machine learning can warn about jet engine failures early enough to act, and how many false alarms that costs. It uses NASA's C-MAPSS turbofan degradation dataset (FD001: engines run to failure). The experiments cover:

1. **Remaining useful life (RUL) regression:** predict how many cycles an engine has left (RMSE).
2. **Failure warning:** flag cycles where an engine will fail within 30 cycles. Random forest (main model) vs logistic regression.
3. **Lead time and false alarms:** how many cycles of warning the first alert gives, and how many early alerts each model raises.
4. **Generalization:** whether a model trained on one operating condition works on another.

## Method

- **Split:** each dataset's run-to-failure engines are split 80/20 by engine (seed 42). FD001 has 100 engines (80 fit, 20 held out). FD002 has 260 (208 fit, 52 held out). All cycles of an engine stay on one side.
- **Improved model:** trains on FD001 and FD002 together. Its alert rule (threshold and alerts-in-a-row) is tuned by 5-fold cross-validation on the fit engines only.
- **Regimes:** FD002 has six operating conditions. Sensors can be standardized within each regime, with regimes found by K-means on the three operating settings. The normalization is fitted on the fit engines only.

## Setup

```
py -m pip install -r requirements.txt
```

## Run

Run everything, in order:

```
py run_all.py
```

Or run one step:

| Script | What it does |
|---|---|
| `cmapss_baseline.py` | RUL regression: always-average baseline vs single-cycle vs 10-cycle rolling features (RMSE) |
| `cmapss_classify.py` | Fail within 30 cycles: random forest vs logistic regression |
| `cmapss_leadtime.py` | Lead time and early alerts on the test engines |
| `cmapss_improved.py` | Improved model: both datasets together, tuned alert rule, compared with the current method |
| `check_generalization.py` | Robustness: FD001 to FD001, FD002 to FD002, and FD001 to FD002 (transfer) |
| `cmapss_splits.py` | Repeats the full experiment on five engine splits (seeds 42, 1, 2, 3, 4) |
| `make_figures.py` | Generates the report figures under `maintenance_results/figures/` |
| `make_report.py` | Builds `Maintenance_Report.pdf` from the saved results |
| `make_presentation.py` | Builds `Maintenance_Presentation.pptx` from the saved results |

Results are written to `maintenance_results/` (not tracked by git).

## Layout

```
cmapss_baseline.py          RUL regression (step 1)
cmapss_classify.py          fail within 30 cycles (step 2)
cmapss_leadtime.py          lead time and early alerts (step 3)
cmapss_improved.py          improved model: both datasets, tuned alert rule (step 4)
cmapss_splits.py            five engine splits (step 5)
check_generalization.py     robustness check across operating conditions
make_figures.py             report figures (step 6)
make_report.py              report PDF
make_presentation.py        10-minute presentation (PowerPoint)
run_all.py                  runs the steps in order
src/
  common.py                 paths and shared settings
  cmapss.py                 C-MAPSS loading, labels, rolling features, models, lead-time summaries
data/cmapss/                NASA C-MAPSS files (FD001 to FD004)
```

## Data

- **CMAPSS Jet Engine Simulated Data**: NASA Prognostics Center of Excellence. Saxena, A., Goebel, K., Simon, D., and Eklund, N. (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM08. Downloaded from [NASA's data portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).

## Notes

- All models use a fixed random seed (42), so results repeat.
- C-MAPSS is simulated data. The results show what the models can do on this benchmark, not performance in a real plant.
