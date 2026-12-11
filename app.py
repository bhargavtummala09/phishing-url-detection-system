"""Interactive Streamlit UI for Phishing URL Detection & Feature Analysis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analyze import compute_feature_comparison
from src.dataset import DEFAULT_DATASET_PATH, build_feature_matrix, load_url_dataset
from src.main import DEFAULT_MODEL_PATH, train_and_evaluate
from src.ml_models import PhishingDetectorPipeline

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")
st.title("Phishing URL Detection")
st.caption("DSA I (Strings) • Cybersecurity • Machine Learning")


@st.cache_resource
def get_pipeline() -> PhishingDetectorPipeline:
    if not DEFAULT_MODEL_PATH.exists():
        pipeline, _ = train_and_evaluate()
        return pipeline
    return PhishingDetectorPipeline.load(DEFAULT_MODEL_PATH)


@st.cache_data
def get_analysis_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float] | None]:
    df, has_age = load_url_dataset(DEFAULT_DATASET_PATH)
    feat_df, labels, _ = build_feature_matrix(df, include_domain_age=has_age)
    cont_df, rates_df, age_summary = compute_feature_comparison(feat_df, labels)
    return df, cont_df, rates_df, age_summary


pipeline = get_pipeline()
tab_predict, tab_analyze, tab_metrics = st.tabs(
    ["Check a URL", "Feature Analysis (Phishing vs Safe)", "Model Accuracy Report"]
)

with tab_predict:
    st.subheader("Classify a URL")
    url_input = st.text_input(
        "Enter URL",
        value="http://192.168.1.55/paypal-verify/login.php?session=99123",
    )
    col1, col2 = st.columns(2)
    with col1:
        use_live_whois = st.checkbox("Query live RDAP for domain age (requires internet)", value=False)
    with col2:
        manual_age = st.number_input("Optional domain age (days, -1 = unknown)", min_value=-1, value=-1)

    if st.button("Analyze & Classify", type="primary") and url_input.strip():
        age_arg = None if manual_age < 0 else float(manual_age)
        result = pipeline.predict_url(url_input.strip(), domain_age_days=age_arg, live_whois=use_live_whois)
        if result["prediction"] == "phishing":
            st.error(f"PHISHING DETECTED (Risk: {result['phishing_probability'] * 100:.1f}%)")
        else:
            st.success(f"SAFE URL (Confidence: {result['confidence'] * 100:.1f}%)")

        st.markdown("**Observed Signals:**")
        for sig in result["signals"]:
            st.markdown(f"- {sig}")

        st.markdown("**Extracted Features:**")
        st.dataframe(pd.DataFrame([result["features"]]).T.rename(columns={0: "Value"}))

with tab_analyze:
    raw_df, cont_df, rates_df, age_summary = get_analysis_data()
    st.subheader(f"Dataset Feature Comparison ({len(raw_df)} URLs)")
    st.markdown("### Length, Special Characters & Lexical Complexity")
    st.dataframe(cont_df, use_container_width=True)

    fig_len = px.bar(
        cont_df[cont_df["group"] == "Length Features"].melt(
            id_vars=["feature"], value_vars=["safe_mean", "phishing_mean"], var_name="Class", value_name="Mean"
        ),
        x="feature",
        y="Mean",
        color="Class",
        barmode="group",
        title="Mean Length Features: Safe vs Phishing",
    )
    st.plotly_chart(fig_len, use_container_width=True)

    st.markdown("### IP in URL, Protocol & Obfuscation Rates (%)")
    st.dataframe(rates_df, use_container_width=True)

    if age_summary is not None:
        st.markdown("### Domain Age Comparison")
        c1, c2, c3 = st.columns(3)
        c1.metric("Safe Median Age", f"{age_summary['safe_median_days']:.0f} days")
        c2.metric("Phishing Median Age", f"{age_summary['phishing_median_days']:.0f} days")
        c3.metric("Phishing < 180 Days", f"{age_summary['phishing_new_domain_pct']:.1f}%")

with tab_metrics:
    st.subheader("Classifier Comparison & Confusion Matrix")
    if pipeline.evaluation_reports:
        rows = [
            {
                "Model": r.model_name,
                "Accuracy": f"{r.accuracy * 100:.2f}%",
                "Precision": r.precision,
                "Recall": r.recall,
                "F1-Score": r.f1,
                "ROC-AUC": r.roc_auc,
            }
            for r in pipeline.evaluation_reports
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        best = max(pipeline.evaluation_reports, key=lambda r: (r.f1, r.accuracy))
        st.markdown(f"**Active Model:** `{best.model_name}`")
        if best.top_features:
            imp_df = pd.DataFrame(best.top_features, columns=["Feature", "Importance"])
            st.plotly_chart(
                px.bar(imp_df, x="Importance", y="Feature", orientation="h", title="Top 10 Predictive Features"),
                use_container_width=True,
            )
