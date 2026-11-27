"""Streamlit dashboard for alternative credit scoring of gig workers and students."""

import pandas as pd
import plotly.express as px
import streamlit as st

from model import (
    DATA_PATH,
    FEATURE_COLUMNS, affordability_assessment, explain_score, financial_health,
    fraud_flags, loan_offer, score_profiles, train_model,
)

st.set_page_config(page_title="AltScore India", page_icon="💳", layout="wide")


@st.cache_resource
def get_assets(data_version: int):
    """Reload cached model/data when the generated CSV changes."""
    return train_model()


model, raw_data = get_assets(DATA_PATH.stat().st_mtime_ns)
scored_data = score_profiles(model, raw_data)

st.title("AltScore India")
st.caption("Alternative credit intelligence for gig workers and students · Prototype only, not a lending decision system.")

evaluator_tab, analytics_tab = st.tabs(["Individual Credit Evaluator", "Portfolio & Data Analytics"])

with evaluator_tab:
    st.subheader("Evaluate an applicant")
    left, right = st.columns(2)
    with left:
        income = st.number_input("Monthly income (INR)", min_value=0, max_value=200_000, value=28_000, step=1_000)
        consistency = st.slider("Income consistency score", 1, 10, 7)
        bills = st.slider("On-time utility bills (%)", 0, 100, 85)
    with right:
        balance = st.number_input("Average monthly balance (INR)", min_value=0, max_value=250_000, value=15_000, step=1_000)
        upi = st.slider("UPI transactions per month", 0, 200, 35)
        micro_loans = st.slider("Existing micro-loans", 0, 5, 0)

    profile = pd.DataFrame([{
        "monthly_income_inr": income, "income_consistency_score": consistency,
        "on_time_utility_bills_pct": bills, "avg_monthly_balance_inr": balance,
        "upi_transaction_frequency": upi, "existing_micro_loans": micro_loans,
    }])[FEATURE_COLUMNS]
    result = score_profiles(model, profile).iloc[0]
    score = int(result["alternative_credit_score"])
    amount, rate = loan_offer(score, income)
    affordability = affordability_assessment(income, score)
    cash_health = financial_health(profile.iloc[0].to_dict())

    st.divider()
    a, b, c, d = st.columns(4)
    a.metric("Alternative Credit Score", f"{result['alternative_credit_score']} / 900")
    b.metric("Risk Category", result["risk_category"])
    c.metric("Recommended loan ceiling", f"₹{amount:,.0f}")
    d.metric("Indicative annual rate", f"{rate:.1f}%")
    st.progress(int((result["alternative_credit_score"] - 300) / 600 * 100), text="Score scale: 300 (weak) to 900 (strong)")
    st.caption(f"Model-estimated default probability: {result['default_probability']:.1%}")
    affordability_col, buffer_col = st.columns(2)
    affordability_col.info(f"**Safe monthly EMI:** ₹{affordability['safe_emi']:,.0f} ({affordability['income_ratio']:.0%} of income) · {affordability['health']}")
    buffer_col.info(f"**Financial health:** {cash_health['label']} · cash buffer = {cash_health['buffer_months']:.1f} months of income")

    drivers = explain_score(profile.iloc[0].to_dict())
    pcol, ncol = st.columns(2)
    with pcol:
        st.markdown("#### Positive score drivers")
        for driver in drivers["positive"] or ["No standout positive drivers yet."]:
            st.success(driver)
    with ncol:
        st.markdown("#### Factors to improve")
        for driver in drivers["negative"] or ["No major negative drivers identified."]:
            st.warning(driver)

    st.markdown("#### What-if score simulator")
    st.caption("See how positive behavioural changes could influence the score. This is illustrative, not a guarantee of credit approval.")
    sim_one, sim_two = st.columns(2)
    with sim_one:
        improved_bills = st.slider("Future on-time bills (%)", bills, 100, min(100, bills + 10), key="sim_bills")
    with sim_two:
        improved_balance = st.number_input("Future average balance (INR)", min_value=int(balance), max_value=250_000,
                                           value=int(balance), step=1_000, key="sim_balance")
    scenario = profile.copy()
    scenario.loc[0, "on_time_utility_bills_pct"] = improved_bills
    scenario.loc[0, "avg_monthly_balance_inr"] = improved_balance
    scenario_score = int(score_profiles(model, scenario).iloc[0]["alternative_credit_score"])
    st.metric("Potential scenario score", f"{scenario_score} / 900", delta=f"{scenario_score - score:+d} points")

    review_flags = fraud_flags(profile.iloc[0].to_dict())
    if review_flags:
        st.markdown("#### Review flags")
        for flag in review_flags:
            st.warning(f"Manual review: {flag}")
    else:
        st.success("No basic transaction-pattern review flags detected.")

with analytics_tab:
    st.subheader("Portfolio overview")
    one, two, three = st.columns(3)
    one.metric("Profiles", f"{len(scored_data):,}")
    two.metric("Average credit score", f"{scored_data['alternative_credit_score'].mean():.0f}")
    three.metric("Observed high-risk rate", f"{raw_data['default_risk'].mean():.1%}")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        fig = px.histogram(scored_data, x="alternative_credit_score", nbins=24, color="risk_category",
                           category_orders={"risk_category": ["Low Risk", "Medium Risk", "High Risk"]},
                           title="Alternative credit score distribution", labels={"alternative_credit_score": "Credit score"})
        st.plotly_chart(fig, use_container_width=True)
    with chart_right:
        labels = raw_data["default_risk"].map({0: "Low Risk (no default)", 1: "High Risk (default)"})
        fig = px.pie(names=labels.value_counts().index, values=labels.value_counts().values, hole=0.45,
                     title="Observed default-risk breakdown")
        st.plotly_chart(fig, use_container_width=True)

    importance = pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": model.feature_importances_}).sort_values("Importance")
    fig = px.bar(importance, x="Importance", y="Feature", orientation="h", title="Random Forest feature importance")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Responsible scoring monitor")
    st.caption("Applicant type and region are monitored for portfolio parity only; neither is used as a model feature.")
    fairness = (scored_data.groupby("applicant_type", as_index=False)
                .agg(applicants=("user_id", "count"), average_score=("alternative_credit_score", "mean"),
                     observed_default_rate=("default_risk", "mean")))
    fairness["average_score"] = fairness["average_score"].round(0).astype(int)
    fairness["observed_default_rate"] = (fairness["observed_default_rate"] * 100).round(1).astype(str) + "%"
    st.dataframe(fairness, use_container_width=True, hide_index=True)
    with st.expander("View scored portfolio data"):
        st.dataframe(scored_data, use_container_width=True, hide_index=True)
