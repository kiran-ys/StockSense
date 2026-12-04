import common as c
import streamlit as st

c.page("Academic Results", "🎓")
st.caption("24BECSE521 · Data Mining and Wrangling — every module mapped to working code.")

tabs = st.tabs(
    ["Data (M4–M5)", "Preprocessing (M1)", "Association rules (M2)", "Classification (M3)", "Novel features"]
)
with tabs[0]:
    st.markdown(
        "Prices & global indicators via **Web APIs**, news via **XML (RSS) / HTML scraping**, stored in "
        "**SQLite**, raw copies in **CSV, JSON, HDF5, Excel**; pandas loaders read every format."
    )
    for f in (
        "eda_normalised_prices.png",
        "eda_news_coverage.png",
        "eda_volume_vs_news.png",
        "eda_return_correlation.png",
    ):
        c.figure(f)
with tabs[1]:
    st.markdown(
        "Cleaning (templated news, vendor glitch days), missing-data strategy, finance-tuned VADER "
        "sentiment, 28 engineered features, discretization & binarization, feature selection, PCA."
    )
    for f in ("prep_label_distribution.png", "prep_mutual_info.png", "prep_pca_variance.png"):
        c.figure(f)
with tabs[2]:
    for name in ("compact_itemsets", "partition_algorithm", "apriori_vs_fpgrowth"):
        t = c.table(name)
        if t is not None:
            st.markdown(f"**{name.replace('_', ' ').title()}**")
            c.show_table(t, hide_index=True)
    r = c.rules()
    st.markdown(
        f"**Prediction rules:** {len(r)} mined on training data — "
        f"{(r.status == 'validated').sum()} validated on unseen data, {(r.status == 'failed').sum()} failed."
    )
    c.show_table(
        r[r.status == "validated"]
        .sort_values("test_lift", ascending=False)
        .head(25)[["antecedent", "consequent", "support", "confidence", "lift", "test_confidence", "test_lift"]],
        hide_index=True,
    )
    for f in ("rules_top_train_vs_test.png", "rules_apriori_vs_fpgrowth.png", "rules_support_confidence.png"):
        c.figure(f)
with tabs[3]:
    for name, title in (
        ("model_comparison", "3-class UP/DOWN/FLAT (test period)"),
        ("up_signal_evaluation", "Binary UP signal — top 20% confident days"),
        ("tool_crosscheck", "Same split in three course tools: scikit-learn, Weka, Orange"),
    ):
        t = c.table(name)
        if t is not None:
            st.markdown(f"**{title}**")
            c.show_table(t, hide_index=True)
    for f in (
        "cls_model_comparison.png",
        "cls_confusion_matrices.png",
        "cls_tuning.png",
        "cls_decision_tree.png",
        "cls_walk_forward.png",
    ):
        c.figure(f)
with tabs[4]:
    for name in (
        "surprise_vs_move",
        "coverage_vs_move",
        "deja_vu_evaluation",
        "mirror_mode_rules",
        "ripple_rules",
        "finbert_vs_vader",
    ):
        t = c.table(name)
        if t is not None:
            st.markdown(f"**{name.replace('_', ' ').title()}**")
            c.show_table(t.head(15))
    for f in ("usp_news_surprise.png", "usp_deja_vu.png"):
        c.figure(f)
