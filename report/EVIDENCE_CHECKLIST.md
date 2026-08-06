# Evidence checklist

Generated code and reports cannot truthfully fabricate UI screenshots. After
running the pipeline twice, place your own screenshots in `report/screenshots/`
and tick each item below.

- [ ] Airflow Graph/Grid view: one complete DAG run with every task green.
- [ ] Airflow individual task log: successful task completion and no errors.
- [ ] TensorBoard Scalars: training/validation loss, binary accuracy, and AUC.
- [ ] TFMA overall metrics and `Gender` slices.
- [ ] TFMA `family_history_with_overweight` slices.
- [ ] TFMA Fairness Indicators dashboard.
- [ ] TFMA side-by-side comparison of two evaluator runs.
- [ ] What-If counterfactual 1: change Weight.
- [ ] What-If counterfactual 2: change FAF (physical activity).
- [ ] What-If counterfactual 3: change family history.
- [ ] What-If Performance & Fairness threshold analysis.
- [ ] Partial dependence plots (`outputs/what_if/partial_dependence.html`).

Do not claim a screenshot or finding in the final PDF unless it came from your
actual run. Use `counterfactual_analysis.py` to identify a near-threshold record
and reproduce the same changes in What-If Tool.
