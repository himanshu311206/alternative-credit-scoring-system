"""Generate reproducible synthetic alternative-credit data for the demo."""

from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_FILE = Path(__file__).with_name("credit_data.csv")
RANDOM_SEED = 42

FIRST_NAMES = ["Aarav", "Diya", "Vivaan", "Ananya", "Arjun", "Isha", "Kabir", "Meera", "Rohan", "Kavya"]
LAST_NAMES = ["Sharma", "Patel", "Kumar", "Singh", "Gupta", "Reddy", "Das", "Nair", "Jain", "Iyer"]


def generate_credit_data(n_rows: int = 1_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create records whose default label is correlated with financial behaviour."""
    rng = np.random.default_rng(seed)
    income = np.clip(rng.lognormal(mean=np.log(28_000), sigma=0.55, size=n_rows), 5_000, 150_000).round().astype(int)
    consistency = rng.integers(1, 11, n_rows)
    bills = np.clip(rng.normal(78, 18, n_rows), 5, 100).round(1)
    balance = np.clip(income * rng.uniform(0.05, 1.25, n_rows) + rng.normal(0, 3_000, n_rows), 0, 120_000).round().astype(int)
    upi_frequency = np.clip(rng.poisson(35, n_rows) + (income / 8_000).astype(int), 1, 180)
    micro_loans = np.clip(rng.poisson(0.8, n_rows), 0, 5)
    applicant_type = rng.choice(["Gig Worker", "Student"], size=n_rows, p=[0.68, 0.32])
    region = rng.choice(["North", "South", "East", "West", "Central"], size=n_rows)

    # A probabilistic label preserves realism while giving the model meaningful signal.
    risk_logit = (
        1.8
        - 0.000022 * income
        - 0.25 * consistency
        - 0.035 * bills
        - 0.000018 * balance
        - 0.012 * upi_frequency
        + 0.42 * micro_loans
        + rng.normal(0, 0.6, n_rows)
    )
    default_probability = 1 / (1 + np.exp(-risk_logit))
    default_risk = rng.binomial(1, default_probability)

    names = [f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}" for _ in range(n_rows)]
    return pd.DataFrame(
        {
            "user_id": [f"GW{index:04d}" for index in range(1, n_rows + 1)],
            "name": names,
            "monthly_income_inr": income,
            "income_consistency_score": consistency,
            "on_time_utility_bills_pct": bills,
            "avg_monthly_balance_inr": balance,
            "upi_transaction_frequency": upi_frequency,
            "existing_micro_loans": micro_loans,
            # Portfolio-only fields: deliberately excluded from the score model.
            "applicant_type": applicant_type,
            "region": region,
            "default_risk": default_risk,
        }
    )


if __name__ == "__main__":
    data = generate_credit_data()
    data.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(data):,} records to {OUTPUT_FILE}")
