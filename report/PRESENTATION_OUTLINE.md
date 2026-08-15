# Eight-slide presentation outline

## Slide 1 — Problem and team

- Predict binary obesity status from eating habits and physical condition.
- Team members, section, team number, and responsibilities.

## Slide 2 — Data and risks

- 2,111 rows; 16 legitimate predictors; 57% not obese / 43% obese.
- No missing values; mixed numeric and categorical inputs.
- Excluded `NObeyesdad` because it directly determines the binary label.

## Slide 3 — Pipeline architecture

- Diagram: ExampleGen → StatisticsGen → SchemaGen → ExampleValidator →
  Transform → Trainer → Evaluator → Pusher.
- Resolver supplies the latest blessed baseline; MLMD provides audit history.

## Slide 4 — Validation and transformation

- Show schema/anomaly output and health result.
- Numeric z-score scaling; categorical vocabulary encoding with OOV handling.

## Slide 5 — Model and training

- Embeddings + 64/32-unit dense network, dropout, binary cross entropy.
- Show TensorBoard curves and interpret fit/overfit behavior.

## Slide 6 — TFMA and fairness

- Show the native interactive `render_slicing_metrics` widget for overall,
  Gender, and family-history slices; use the controls to switch between
  accuracy, AUC, precision, recall, and example count.
- Show the native Fairness Indicators widgets and compare TPR, FPR, and FNR.
- Identify the weakest slice with its sample count and explain why accuracy
  alone is not sufficient.

## Slide 7 — What-If findings

- Three counterfactuals, threshold fairness chart, and partial dependence plot.
- Explain meaningful and concerning behavior without making causal claims.

## Slide 8 — Production reflection

- Monitoring, drift validation, privacy/governance, calibration, and retraining.
- Limitations: mostly synthetic data, three countries, BMI-proxy effect, no
  causal interpretation. End with the live Airflow/TFMA demonstration.
