# Coffee Market Dashboard

An interactive Streamlit dashboard for historical coffee prices and held-out model evaluation.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Deploy this repository with Streamlit Community Cloud and set `app.py` as the app entry point. Keep the repository and dashboard accessible to the intended reviewers.

## Included data

- `coffee_feature_data.csv`: historical price and feature data used for the price trend.
- `test_predictions.csv`: held-out actual prices and predictions from three models.
- `model_evaluation.csv`: evaluation metrics for the three models.

The supplied data files do not identify the original data provider, citation, currency, or price contract unit. Add the dataset source and citation before final submission. The supplied `latest_forecast.csv` contains a multi-value forecast cell and is intentionally excluded from the dashboard until it is corrected.

