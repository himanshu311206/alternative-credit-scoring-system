"""Training, scoring, and explanation utilities for the credit dashboard."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from generate_data import generate_credit_data

DATA_PATH = Path(__file__).with_name("credit_data.csv")
FEATURE_COLUMNS = [
    "monthly_income_inr",
    "income_consistency_score",
    "on_time_utility_bills_pct",
    "avg_monthly_balance_inr",
    "upi_transaction_frequency",
    "existing_micro_loans",
]


def load_data() -> pd.DataFrame:
    """Load the demo data, generating it automatically on the first launch."""
    if not DATA_PATH.exists():
        generate_credit_data().to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def train_model(data: pd.DataFrame | None = None) -> tuple[RandomForestClassifier, pd.DataFrame]:
    """Train a stable random-forest default-probability model."""
    data = load_data() if data is None else data
    classifier = RandomForestClassifier(
        n_estimators=350, max_depth=8, min_samples_leaf=4, class_weight="balanced", random_state=42
    )
    classifier.fit(data[FEATURE_COLUMNS], data["default_risk"])
    return classifier, data


def _behaviour_strength(profile: pd.DataFrame) -> np.ndarray:
    """Normalize meaningful financial behaviours into a 0-1 strength signal."""
    p = profile
    income = np.clip(p["monthly_income_inr"].to_numpy() / 75_000, 0, 1)
    consistency = np.clip(p["income_consistency_score"].to_numpy() / 10, 0, 1)
    bills = np.clip(p["on_time_utility_bills_pct"].to_numpy() / 100, 0, 1)
    balance = np.clip(p["avg_monthly_balance_inr"].to_numpy() / 50_000, 0, 1)
    upi = np.clip(p["upi_transaction_frequency"].to_numpy() / 80, 0, 1)
    loans = np.clip(p["existing_micro_loans"].to_numpy() / 5, 0, 1)
    return 0.12 * income + 0.20 * consistency + 0.32 * bills + 0.20 * balance + 0.10 * upi + 0.06 * (1 - loans)


def score_profiles(model: RandomForestClassifier, profiles: pd.DataFrame) -> pd.DataFrame:
    """Return predicted default probability and a calibrated 300-900 alternative score."""
    missing = set(FEATURE_COLUMNS) - set(profiles.columns)
    if missing:
        raise ValueError(f"Missing score inputs: {', '.join(sorted(missing))}")
    result = profiles.copy()
    default_probability = model.predict_proba(result[FEATURE_COLUMNS])[:, 1]
    # Blend learned risk (70%) with an interpretable behavioural signal (30%).
    creditworthiness = np.clip(0.70 * (1 - default_probability) + 0.30 * _behaviour_strength(result), 0, 1)
    result["default_probability"] = default_probability
    result["alternative_credit_score"] = np.clip(np.rint(300 + 600 * creditworthiness), 300, 900).astype(int)
    result["risk_category"] = pd.cut(
        result["default_probability"], bins=[-0.01, 0.20, 0.45, 1.0], labels=["Low Risk", "Medium Risk", "High Risk"]
    ).astype(str)
    return result


def explain_score(profile: dict[str, Any]) -> dict[str, list[str]]:
    """Create human-readable rule-based reasons; lists contain at most three items each."""
    positives, negatives = [], []
    if profile["on_time_utility_bills_pct"] >= 90:
        positives.append("Excellent on-time utility payment history")
    elif profile["on_time_utility_bills_pct"] < 65:
        negatives.append("Utility bill payment history needs improvement")
    if profile["income_consistency_score"] >= 8:
        positives.append("Highly consistent monthly income")
    elif profile["income_consistency_score"] <= 4:
        negatives.append("Irregular monthly income pattern")
    if profile["avg_monthly_balance_inr"] >= 20_000:
        positives.append("Strong average monthly account balance")
    elif profile["avg_monthly_balance_inr"] < 5_000:
        negatives.append("Low end-of-month account balance")
    if profile["upi_transaction_frequency"] >= 45:
        positives.append("Regular digital transaction activity")
    elif profile["upi_transaction_frequency"] < 10:
        negatives.append("Limited UPI transaction history")
    if profile["existing_micro_loans"] == 0:
        positives.append("No active micro-loan burden")
    elif profile["existing_micro_loans"] >= 3:
        negatives.append("Several existing micro-loans increase repayment pressure")
    if profile["monthly_income_inr"] >= 35_000:
        positives.append("Above-average monthly earning capacity")
    elif profile["monthly_income_inr"] < 12_000:
        negatives.append("Lower monthly income limits repayment capacity")
    return {"positive": positives[:3], "negative": negatives[:3]}


def loan_offer(score: int, monthly_income: float) -> tuple[int, float]:
    """Return a demo loan ceiling and annual interest rate based on score bands."""
    if score >= 750:
        multiplier, rate = 2.5, 12.0
    elif score >= 650:
        multiplier, rate = 1.7, 16.0
    elif score >= 550:
        multiplier, rate = 1.0, 21.0
    else:
        multiplier, rate = 0.5, 28.0
    return int(round(min(monthly_income * multiplier, 150_000) / 1_000) * 1_000), rate


def affordability_assessment(monthly_income: float, score: int) -> dict[str, float | str]:
    """Return an income-sensitive repayment guardrail for the applicant."""
    safe_ratio = 0.18 if score >= 700 else 0.14 if score >= 550 else 0.10
    safe_emi = int(round(monthly_income * safe_ratio / 100) * 100)
    health = "Comfortable" if score >= 700 else "Watch repayment capacity" if score >= 550 else "Conservative lending advised"
    return {"safe_emi": safe_emi, "income_ratio": safe_ratio, "health": health}


def fraud_flags(profile: dict[str, Any]) -> list[str]:
    """Lightweight, review-only anomaly rules. Flags never automatically decline an applicant."""
    flags: list[str] = []
    income = float(profile["monthly_income_inr"])
    balance = float(profile["avg_monthly_balance_inr"])
    upi = int(profile["upi_transaction_frequency"])
    loans = int(profile["existing_micro_loans"])
    if upi >= 140:
        flags.append("Unusually high UPI activity — verify transaction pattern")
    if income > 0 and balance > income * 3:
        flags.append("Balance is unusually high relative to declared income — verify source")
    if loans >= 4:
        flags.append("High active micro-loan count — check repayment obligations")
    if income < 10_000 and upi > 90:
        flags.append("Transaction volume is high relative to declared income")
    return flags


def financial_health(profile: dict[str, Any]) -> dict[str, float | str]:
    """Generate an interpretable cash-buffer health indicator for the current profile."""
    income = max(float(profile["monthly_income_inr"]), 1)
    buffer_months = float(profile["avg_monthly_balance_inr"]) / income
    label = "Strong cash buffer" if buffer_months >= 0.75 else "Developing cash buffer" if buffer_months >= 0.25 else "Limited cash buffer"
    return {"buffer_months": buffer_months, "label": label}
