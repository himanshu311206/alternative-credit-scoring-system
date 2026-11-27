# AltScore India

A Streamlit prototype for alternative credit scoring of gig workers and students.

## Features

- Random Forest default-risk prediction and a 300–900 alternative credit score
- Explainable score drivers, loan/EMI affordability guidance, and fraud review flags
- What-if simulator, portfolio analytics, and responsible-scoring monitoring

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

`credit_data.csv` is included for an immediately runnable demo. Regenerate it with:

```powershell
python generate_data.py
```
