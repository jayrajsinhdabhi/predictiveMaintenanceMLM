# predictiveMaintenanceMLM

Predictive maintenance experiments for the ENGI37926 Engineering Artificial Intelligence group project (Sheridan College).

The project asks whether machine learning can flag machines likely to fail, and how much warning it gives. It works in two parts:

1. **AI4I 2020** (simulated CNC milling): classify whether a run fails. Compared with a physics-rule baseline.
2. **NASA C-MAPSS FD001** (simulated jet engines run to failure): predict remaining life, classify failure within 30 cycles, and measure lead time.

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
| `predictive_maintenance.py` | AI4I: logistic regression, decision tree, random forest, with a precision-floor threshold (course script) |
| `rule_baseline.py` | AI4I: physics-rule baseline on the same test split |
| `cmapss_baseline.py` | C-MAPSS: random forest regression of remaining useful life (RUL) |
| `cmapss_classify.py` | C-MAPSS: classify whether an engine fails within 30 cycles |
| `cmapss_leadtime.py` | C-MAPSS: lead time at the first alert, and early alerts per engine |

Results are written to `maintenance_results/` (not tracked by git).

## Layout

```
predictive_maintenance.py   AI4I course script (data loading, three models)
rule_baseline.py            step 1 entry point
cmapss_baseline.py          step 2 entry point
cmapss_classify.py          step 3 entry point
cmapss_leadtime.py          step 4 entry point
run_all.py                  runs every step in order
src/
  common.py                 paths and shared settings
  rules.py                  physics rules for AI4I
  cmapss.py                 C-MAPSS loading, labels, models, lead-time metrics
data/cmapss/                NASA C-MAPSS files (FD001 used)
ai4i2020.csv                AI4I 2020 dataset (also as ai4i2020.zip)
```

## Data

- **AI4I 2020 Predictive Maintenance Dataset**: Matzka, S. (2020), UCI Machine Learning Repository, [DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C). Licensed CC BY 4.0.
- **CMAPSS Jet Engine Simulated Data**: NASA Prognostics Center of Excellence. Saxena, A., Goebel, K., Simon, D., and Eklund, N. (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM08. Downloaded from [NASA's data portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).

## Notes

- All models use a fixed random seed (42), so results repeat.
- The AI4I failure labels come from physics-style rules. The rule baseline matches them exactly, so the AI4I scores mostly show that the models recover those rules. See the report for the full discussion.
