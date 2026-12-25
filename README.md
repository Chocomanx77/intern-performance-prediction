# Intern Performance Prediction Model

Predicts an intern's final performance score (0-100) from their first 4 weeks,
then labels them Excel (>=75), On track, or Struggle (<55).

## Run
    pip install -r requirements.txt
    python generate_data.py
    python train.py
    python predict.py

## Data
**Synthetic** (1000 rows), because no real records were provided. Results show
that the pipeline works, not how well it would work on real interns.

## Results
| Model | CV MAE |
|---|---|
| Baseline (mean) | 9.61 |
| Linear Regression | 5.41 |
| Random Forest | 5.44 |
| XGBoost | 5.49 |

Linear Regression on the test set: MAE 5.13, RMSE 6.43, R2 0.751.
It found 39 of 50 struggling interns and 22 of 38 who excelled.

Linear Regression is on par with the tree models because the synthetic data was
generated from mostly linear relationships.

## Limitations
- Synthetic data.
- Predictions lean toward the average, so some strong interns are labelled On track.
- On real people, use this to offer support, not to make decisions about them.
