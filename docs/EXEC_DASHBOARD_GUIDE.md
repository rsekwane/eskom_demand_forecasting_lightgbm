# Executive Dashboard Guide

The Streamlit app presents:
- **Key KPIs**: MAE, RMSE, WAPE overall and by town.
- **Forecast vs Actual**: Select a town/date range to visualize.
- **Feature Importance**: Global (gain) and SHAP-based (if SHAP is installed).
- **Scenario Toggle**: Adjust assumed load-shedding stage to simulate effects on forecast.

## Running
```bash
streamlit run dashboards/streamlit_app.py
```

## Tips
- Use the date slider to narrow down a week for an executive presentation.
- Export plots via Streamlit's built-in "Download as PNG".
