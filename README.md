# predictiveMaintenanceMLM

Predictive maintenance experiments for the ENGI37926 Engineering Artificial Intelligence group project (Sheridan College).

The project asks whether machine learning can warn about jet engine failures early enough to act, and how many false alarms that costs. It uses NASA's C-MAPSS turbofan degradation dataset (FD001: engines run to failure). The experiments cover:

1. **Remaining useful life (RUL) regression:** predict how many cycles an engine has left.
2. **Failure classification:** flag cycles where an engine will fail within 30 cycles, comparing a single-sensor threshold against three classifiers with rolling features.
3. **Lead time:** how many cycles of warning the first alert gives, and how many false alarms each model raises.
4. **Generalization:** whether a model trained on one operating condition works on another.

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
| `cmapss_baseline.py` | RUL regression: single-cycle vs 10-cycle rolling features vs the always-average baseline |
| `cmapss_classify.py` | Fail within 30 cycles: single-sensor rule vs logistic regression, decision tree, and random forest |
| `cmapss_leadtime.py` | Lead time on in-window engines, and early alerts across all 100 engines |
| `check_generalization.py` | Robustness: FD001 to FD001, FD002 to FD002, and FD001 to FD002 (transfer) |
| `make_figures.py` | Generates the report figures under `maintenance_results/figures/` |

Results are written to `maintenance_results/` (not tracked by git).

## Layout

```
cmapss_baseline.py          step 1 entry point (RUL regression)
cmapss_classify.py          step 2 entry point (fail within 30 cycles)
cmapss_leadtime.py          step 3 entry point (lead time and early alerts)
check_generalization.py     robustness check across operating conditions
make_figures.py             report figures
run_all.py                  runs the steps in order
src/
  common.py                 paths and shared settings
  cmapss.py                 C-MAPSS loading, labels, rolling features, models, lead-time metrics
data/cmapss/                NASA C-MAPSS files (FD001 to FD004)
```

## Data

- **CMAPSS Jet Engine Simulated Data**: NASA Prognostics Center of Excellence. Saxena, A., Goebel, K., Simon, D., and Eklund, N. (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM08. Downloaded from [NASA's data portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).

## Notes

- All models use a fixed random seed (42), so results repeat.
- C-MAPSS is simulated data. The results show what the models can do on this benchmark, not performance in a real plant.
