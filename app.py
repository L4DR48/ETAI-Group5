"""
Client interface: will this customer buy again in the next 90 days, and how much?

    streamlit run app.py

The screens only. Every prediction comes from src/client.py, which uses the same code as
predict.py, so a row gets exactly the probability predict.py gives it. Each purchase is
predicted from itself, train.csv and clientes.csv only.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from src.client import (ACTIONS, EDITABLE_HISTORY, NOT_RECORDED, calibration_table, campaign, campaign_list,
                        category_levels, category_name, category_number, check_history, compare_to_train,
                        customer_purchases, explain_purchase, history_values, load_artifacts, predict_batch,
                        predict_one, purchase_summary, relative_position)
from src.data import CATEGORICALS

st.set_page_config(page_title="Repeat purchase predictor", layout="wide")

# The theme colours (.streamlit/config.toml): one main colour; green and orange only for return / risk
PRIMARY, RETURN, RISK, GREY, LIGHT = "#0F766E", "#2E7D32", "#D97706", "#6B7280", "#E5E7EB"
ACTION_COLORS = {"Key account: retain": RETURN, "Loyal, low value: upsell": RETURN,
                 "At risk: send incentive": RISK, "Low priority": GREY}
FORM_CATEGORICALS = ["payment_type", "transport_method"]                 # in the form; the rest under "More fields"
MORE_CATEGORICALS = [col for col in CATEGORICALS if col not in FORM_CATEGORICALS]
COMPARE_COLUMNS = ["purchase_count_365d", "spend_365d", "prior_purchase_count", "days_since_previous_purchase",
                   "Total a Pagar"]
MISSING = "(not recorded)"                       # a category left empty (shown as "Not recorded", sent as NaN)


# --- Data, loaded once --------------------------------------------------------------------------

@st.cache_resource
def cached_artifacts(config, file_versions):
    # The cache key changes after retraining or regenerating the calibration file.
    return load_artifacts(config)


def get_artifacts():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    client = config.get("client") or {}
    paths = (config["output"]["model_path"], client.get("regression_model_path"),
             client.get("oof_path", "models/oof_predictions.csv"))
    versions = tuple(os.stat(p).st_mtime_ns if p and os.path.isfile(p) else None for p in paths)
    return config, cached_artifacts(config, versions)


@st.cache_data
def test_purchases():
    config, _ = get_artifacts()
    return pd.read_csv(config["data"]["test_path"])


@st.cache_data
def test_predictions(run, spend_run):
    """Every test.csv purchase, each predicted from itself, train.csv and clientes.csv (segment map).
    Not the training rows: the final model has seen them and is over-confident on them."""
    _, artifacts = get_artifacts()
    return predict_batch(test_purchases(), artifacts)


def model_info():
    """The validation scores of the saved model's run (results/runs.csv), or None if it isn't there."""
    config, artifacts = get_artifacts()
    path = config["output"].get("scoreboard", "results/runs.csv")
    if not os.path.exists(path):
        return None
    runs = pd.read_csv(path, dtype={"run": str})
    row = runs[runs["run"] == str(artifacts["bundle"].get("run"))]
    return None if row.empty else row.iloc[-1].to_dict()


def plot_layout(fig, height):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(color="#1F2933"), colorway=[PRIMARY, RISK, RETURN, GREY])
    return fig


def card(title, text, color):
    """A small coloured card (left border and a light tint of `color`)."""
    st.markdown(f"<div style='border-left:6px solid {color};background:{color}14;padding:0.8rem 1rem;"
                f"border-radius:6px'><b>{title}</b><br>{text}</div>", unsafe_allow_html=True)


# --- Sidebar --------------------------------------------------------------------------------------

config, artifacts = get_artifacts()
history = artifacts["history"]
st.sidebar.title("Repeat purchase predictor")
page = st.sidebar.radio("Page", ["New purchase", "Batch file", "About the model"], label_visibility="collapsed",
                        key="page")
st.sidebar.divider()
st.sidebar.caption("Model in use")
info = model_info()
st.sidebar.markdown(f"**Repeat model:** {info['model'] if info else type(artifacts['bundle']['pipeline'][-1]).__name__}")
if info:
    st.sidebar.markdown(f"**F1 (validation):** {info['mean']:.3f} ± {info['std']:.3f}")
st.sidebar.markdown(f"**Threshold:** {artifacts['bundle']['threshold']:.2f}")
regression = artifacts["regression"]
if regression and regression.get("metrics"):
    metrics = regression["metrics"]
    st.sidebar.markdown(f"**Spend model:** MAE {metrics.get('MAE', np.nan):,.0f} EUR · RMSE {metrics.get('RMSE', np.nan):,.0f} EUR")
elif regression is None:
    st.sidebar.markdown("**Spend model:** not available yet")


# --- Page: new purchase ---------------------------------------------------------------------------

def load_example(kind):
    """Fill the form with a test.csv purchase (client.examples in config.yaml). The whole row is kept,
    so its own history columns are used, as predict.py does."""
    row = test_purchases().set_index("ID").loc[config["client"]["examples"][kind]]
    example = row.to_dict() | {"ID": int(row.name)}
    returning = example["customer_id"] in set(history["customer_id"])
    st.session_state.pop("history_key", None)
    st.session_state.update({
        "example_row": example, "result": None,
        "customer_kind": "Returning" if returning else "New",
        **({"f_customer": example["customer_id"]} if returning else {}),   # the selectbox only has train customers
        "f_date": pd.Timestamp(example["purchase_date"]).date(),
        "f_total": float(example["Total a Pagar"]), "f_discount": float(example["Total Desc_ Linha"]),
        **{f"f_{col}": example[col] if pd.notna(example[col]) else MISSING for col in CATEGORICALS},
    })


def category_select(col, levels, container):
    """Selectbox of the training levels of `col` (plus the current value, e.g. a level only in test).
    The options are the original train.csv labels, so that is what the model gets; format_func only
    changes what is shown ("Maybe Tomorrow Payment 7" -> "Payment 7")."""
    options = list(levels[col])
    current = st.session_state.get(f"f_{col}")
    if current is not None and current != MISSING and current not in options:
        options.append(current)
    options = [MISSING] + sorted(options, key=lambda label: (category_number(label) is None,
                                                             category_number(label) or 0, str(label)))
    return container.selectbox(col.replace("_", " ").capitalize(), options, key=f"f_{col}",
                               format_func=lambda v: NOT_RECORDED if v == MISSING else category_name(col, v))


def purchase_from_form(customer_id):
    """The purchase typed in the form, and whether it is still the loaded example (same customer and
    date): then the example's other columns come with it, including its own history columns, as in
    predict.py; otherwise the history is rebuilt from train.csv."""
    form = {"customer_id": customer_id, "purchase_date": st.session_state["f_date"].isoformat(),
            "Total a Pagar": st.session_state["f_total"], "Total Desc_ Linha": st.session_state["f_discount"],
            **{col: (np.nan if st.session_state[f"f_{col}"] == MISSING else st.session_state[f"f_{col}"])
               for col in CATEGORICALS}}
    example = st.session_state.get("example_row")
    if example and example["customer_id"] == customer_id and \
            pd.Timestamp(example["purchase_date"]).date() == st.session_state["f_date"]:
        return example | form, True
    return form, False


def reset_history():
    """Restore the history from the record or the earlier training purchases."""
    for col, value in st.session_state["history_base"].items():
        st.session_state[f"h_{col}"] = value


def history_edits():
    """The editable history values that differ from the computed ones (an empty dict: nothing edited)."""
    edits = {}
    for col, base in st.session_state["history_base"].items():
        value = st.session_state.get(f"h_{col}")
        same = (value is None and base is None) or (value is not None and base is not None and abs(value - base) < 1e-9)
        if not same:
            edits[col] = value
    return edits


def history_editor(purchase, from_record):
    """The main history columns, filled with what the model would use (train.csv, or the purchase record of
    a loaded example; for a new customer, the values of a first purchase), and editable. Refilled when the
    customer, the date or the example change."""
    key = (purchase["customer_id"], purchase["purchase_date"], purchase.get("ID") if from_record else None)
    if st.session_state.get("history_key") != key:
        values = history_values(purchase, artifacts)
        st.session_state["history_base"] = {col: values[col] for col in EDITABLE_HISTORY}
        st.session_state["history_key"] = key
        reset_history()
    st.markdown("**Customer history**")
    columns = st.columns(2)
    shorter = st.expander("30, 90 and 180-day history").columns(2)
    for i, (col, label) in enumerate(EDITABLE_HISTORY.items()):
        whole = col.startswith("purchase_count_") or col in ("prior_purchase_count", "days_since_previous_purchase")
        short_window = col.endswith(("_30d", "_90d", "_180d"))
        container = shorter if short_window else columns
        side = int(col.startswith("spend_")) if short_window else i % 2
        container[side].number_input(
            label, key=f"h_{col}", step=1.0 if whole else (0.01 if col == "past_repeat_rate" else 10.0),
            format="%.0f" if whole else "%.2f", placeholder="Unknown")
    edits = history_edits()
    source = ("History: edited" if edits else
              "History: from the purchase record" if from_record else "History: from train.csv")
    st.caption(f"{source}. When changing recency, check the shorter windows too. "
               "The app updates total spend and average purchase value. Historical gaps and the "
               "minimum, maximum and spread of past amounts stay as recorded.")
    st.button("Reset history", on_click=reset_history, key="reset_history", disabled=not edits)
    return edits, source


def new_purchase_page():
    levels = category_levels(history)
    customer_ids = sorted(history["customer_id"].dropna().unique().tolist())
    new_id = int(max(customer_ids)) + 1                                  # an ID no train purchase has
    defaults = {"customer_kind": "Returning", "f_customer": customer_ids[0], "result": None, "example_row": None,
                "f_date": pd.to_datetime(test_purchases()["purchase_date"]).min().date(),
                "f_total": float(history["Total a Pagar"].median()), "f_discount": 0.0,
                **{f"f_{col}": history[col].mode()[0] for col in CATEGORICALS}}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    st.title("New purchase")
    st.caption("Predict the chance of a repeat purchase and spending over the next 90 days.")
    left, right = st.columns([5, 7], gap="large")

    with left:
        st.caption("Try an example from test.csv")
        examples = st.columns(2)
        examples[0].button("Likely to return", on_click=load_example, args=("high",), key="example_high", width="stretch")
        examples[1].button("Unlikely to return", on_click=load_example, args=("low",), key="example_low", width="stretch")
        with st.container(border=True):
            kind = st.radio("Customer", ["Returning", "New"], horizontal=True, key="customer_kind",
                            format_func=lambda k: f"{k} customer")
            if kind == "Returning":
                customer_id = st.selectbox("Customer ID", customer_ids, key="f_customer",
                                           help="Type to search the customers of train.csv")
            else:
                customer_id = new_id
                st.markdown(f"Customer ID: **{new_id}** (not in train.csv)")
            st.date_input("Purchase date", key="f_date")
            st.number_input("Total a Pagar (EUR)", min_value=0.0, step=10.0, key="f_total")
            for col in FORM_CATEGORICALS:
                category_select(col, levels, st)
            with st.expander("More fields"):
                st.number_input("Total Desc_ Linha (EUR)", min_value=0.0, step=1.0, key="f_discount")
                for col in MORE_CATEGORICALS:
                    category_select(col, levels, st)
        purchase, from_record = purchase_from_form(customer_id)
        with st.container(border=True):
            edits, source = history_editor(purchase, from_record)
        # Clear old results as soon as the purchase, history or model changes.
        state = st.session_state
        inputs = (state["history_key"], state["f_total"], state["f_discount"],
                  tuple(state[f"f_{col}"] for col in CATEGORICALS), tuple(edits.items()),
                  artifacts["bundle"].get("run"), (regression or {}).get("run"))
        if state.get("prediction_inputs") != inputs:
            state["result"] = None
            state["prediction_inputs"] = inputs
        submitted = st.button("Predict", type="primary", width="stretch", key="predict")
        if submitted:
            problems = check_history(history_values(purchase, artifacts, edits)) if edits else []
            if problems:
                st.session_state["result"] = None
                st.warning("Not predicted: the history doesn't fit together.\n\n" + "\n".join(f"- {p}" for p in problems))
            else:
                result = predict_one(purchase, artifacts, edits)
                st.session_state["result"] = result | {
                    "source": source, "explanation": explain_purchase(result["row"], artifacts, edits=edits)}

    result = st.session_state.get("result")
    with right:
        if not result:
            st.info("Fill in the purchase and press Predict.")
            return
        show_result(result)
    show_tabs(result)


def show_result(result):
    probability, threshold = result["probability"], result["threshold"]
    metrics = st.columns(2)
    metrics[0].metric("Probability", f"{probability:.2%}")
    if artifacts["oof"] is not None:                     # position among honest (out-of-fold) probabilities
        metrics[0].caption(f"Higher score than {relative_position(probability, artifacts['oof']):.0f}% "
                           "of validation purchases")
    metrics[1].metric("Decision", "Will return" if result["decision"] else "Won't return")
    if result["spend"] is not None:
        amounts = st.columns(2)
        amounts[0].metric("Spend if they return", f"{result['spend']:,.2f} EUR")
        amounts[1].metric("Expected spend", f"{result['expected_value']:,.2f} EUR")
        st.caption("Expected spend multiplies spend if they return by the unrounded return probability. "
                   "If they do not return, their spend is zero.")

    # Probability bar, with the decision threshold as a vertical line
    fig = go.Figure(go.Bar(x=[probability], y=[""], orientation="h", width=0.5,
                           marker_color=RETURN if result["decision"] else RISK,
                           hovertemplate="probability %{x:.1%}<extra></extra>"))
    fig.add_vline(x=threshold, line_width=3, line_color="#1F2933")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(plot_layout(fig, 120), width="stretch")
    st.caption(f"Line = decision threshold ({threshold:.2f}). {result['source']}.")

    if result["segment"]:
        card(f"Recommended action: {result['segment']}", ACTIONS[result["segment"]], ACTION_COLORS[result["segment"]])
    elif result["decision"]:
        card("Likely to return", "No segment yet: the spend model is not available.", RETURN)
    else:
        card("Unlikely to return", "No segment yet: the spend model is not available.", RISK)

    st.write("")
    with st.container(border=True):
        st.markdown("**Why**")
        explanation = result["explanation"]                      # computed once, when Predict was pressed
        if explanation is None:
            st.caption("Explanations will appear here once src/explain.py is in place.")
        else:
            for sentence in explanation["contributions"]["sentence"].head(3):
                st.markdown(f"- {sentence}")


def show_tabs(result):
    row = result["row"]
    tabs = st.tabs(["Customer history", "Explanation", "Segment map"])

    with tabs[0]:
        summary = result["history_summary"]
        if result["is_new_customer"]:
            st.info("First purchase: no history yet.")
        else:
            past = customer_purchases(row["customer_id"], row["purchase_date"], history)
            fig = go.Figure(go.Scatter(x=past["purchase_date"], y=past["Total a Pagar"], mode="markers+lines",
                                       marker=dict(color=PRIMARY, size=7), line=dict(color=LIGHT),
                                       customdata=past[["payment_type", "transport_method"]],
                                       hovertemplate="%{x|%d %b %Y}: %{y:,.0f} EUR<br>%{customdata[0]}, "
                                                     "%{customdata[1]}<extra></extra>"))
            fig.update_yaxes(title_text="Total a Pagar (EUR)")
            st.plotly_chart(plot_layout(fig, 320), width="stretch")
            st.caption("The customer's purchases in train.csv before this one.")
        cols = st.columns(4)
        cols[0].metric("Purchases before", summary["purchases"])
        cols[1].metric("Last purchase", "none" if summary["last_purchase"] is None else str(summary["last_purchase"]))
        cols[2].metric("Spend in the last 365 days", f"{summary['spend_365d']:,.0f} EUR" if pd.notna(summary["spend_365d"]) else "unknown")
        cols[3].metric("Past repeat rate", f"{summary['past_repeat_rate']:.0%}",
                       help="Manually edited" if "past_repeat_rate" in result["edits"] else
                       f"From {summary['labels_known']} purchases whose 90 days had passed (smoothed towards the average)")

    with tabs[1]:
        models = ["Repeat model"] + (["Spend model"] if artifacts["regression"] else [])
        which = st.radio("Model", models, horizontal=True) if len(models) > 1 else models[0]
        explanation = (result["explanation"] if which == "Repeat model"
                       else explain_purchase(row, artifacts, model="spend", edits=result["edits"]))
        if explanation is None:
            trainer = "main_regression.py" if which == "Spend model" else "main.py"
            st.info(f"Explanations are unavailable. Run python {trainer} to refresh the model and its training sample.")
        else:
            if which == "Spend model":
                st.caption(f"SHAP contributions and LIME weights explain {explanation['units']} if the customer returns.")
                if explanation["prediction"] < 0:
                    st.caption("The model gave a negative estimate. The final spend is set to zero.")
                if explanation["lime"] is None:
                    st.info("Run python main_regression.py to save the training sample needed for LIME.")
            top = explanation["contributions"].head(8).iloc[::-1]
            fig = go.Figure(go.Waterfall(orientation="h", y=top["feature"], x=top["contribution"],
                                         increasing=dict(marker_color=RETURN), decreasing=dict(marker_color=RISK)))
            st.plotly_chart(plot_layout(fig, 360), width="stretch")
            for sentence in explanation["contributions"]["sentence"].head(5):
                st.markdown(f"- {sentence}")
            if explanation.get("lime") is not None:
                rules, r2 = explanation["lime"]
                st.markdown("**Local rules (LIME)**")
                st.dataframe(rules, hide_index=True)
                st.caption(f"Fidelity R² = {r2:.2f}")
                if r2 < 0.3:
                    st.warning("The local rules fit this purchase poorly (R² below 0.3): read them with care.")
        st.markdown("**How this customer compares**")
        percentiles = compare_to_train(row | result["history_values"], history, COMPARE_COLUMNS)
        fig = go.Figure(go.Bar(x=list(percentiles.values()), y=list(percentiles), orientation="h",
                               marker_color=PRIMARY, hovertemplate="%{y}: percentile %{x:.0f}<extra></extra>"))
        fig.update_xaxes(range=[0, 100], title_text="percentile among the train.csv purchases")
        st.plotly_chart(plot_layout(fig, 240), width="stretch")

    with tabs[2]:
        segment_map(result)


def show_purchase_summary(purchases, predictions, show_actions=False):
    summary = purchase_summary(purchases, predictions)
    if show_actions:
        summary["action"] = summary.index.map(ACTIONS)
    st.dataframe(summary, width="stretch", column_config={
        "purchases": "Purchases", "distinct_customers": "Distinct customers",
        "mean_probability": st.column_config.NumberColumn("Mean probability", format="percent"),
        "mean_expected_spend": st.column_config.NumberColumn("Mean expected spend", format="%.2f EUR"),
        "action": "Suggested action",
    })
    st.caption("Each customer counts once per group and can appear in several groups.")
    if "mean_expected_spend" in summary:
        st.caption("Each amount is an average per purchase. A customer's 90-day forecasts can overlap, "
                   "so adding them could count the same future spending twice.")


def segment_map(result):
    predictions = test_predictions(artifacts["bundle"].get("run"), (regression or {}).get("run"))
    threshold = result["threshold"]
    if artifacts["regression"] is None:
        st.info("The segment map needs the spend model, which is not available yet. "
                "Meanwhile: the probability of every test.csv purchase.")
        fig = go.Figure(go.Histogram(x=predictions["probability"], nbinsx=40, marker_color=PRIMARY))
        fig.add_vline(x=threshold, line_width=2, line_color="#1F2933")
        fig.add_vline(x=result["probability"], line_width=2, line_dash="dash", line_color=RISK)
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="probability")
        fig.update_yaxes(title_text="test.csv purchases")
        st.plotly_chart(plot_layout(fig, 340), width="stretch")
        st.caption("Solid line = decision threshold; dashed line = this purchase.")
        return
    cuts = artifacts["cuts"]
    hover = ("<br>Return probability %{x:.2%}<br>Spend if they return %{y:,.2f} EUR"
             "<br>Expected spend %{customdata[1]:,.2f} EUR<extra></extra>")
    fig = go.Figure(go.Scatter(x=predictions["probability"], y=predictions["spend"], mode="markers",
                               marker=dict(color=PRIMARY, size=6, opacity=0.45), customdata=predictions[["ID", "expected_value"]],
                               hovertemplate="ID %{customdata[0]}" + hover, name="test.csv"))
    fig.add_trace(go.Scatter(x=[result["probability"]], y=[result["spend"]], mode="markers", name="this purchase",
                             customdata=[[result["row"]["ID"], result["expected_value"]]], hovertemplate="This purchase" + hover,
                             marker=dict(color=RISK, size=16, symbol="star", line=dict(color="white", width=1))))
    fig.add_vline(x=cuts["probability"], line_color=GREY, line_dash="dot")
    fig.add_hline(y=cuts["spend"], line_color=GREY, line_dash="dot")
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="probability of returning")
    fig.update_yaxes(title_text="spend if they return (EUR)")
    st.plotly_chart(plot_layout(fig, 420), width="stretch")
    purchases = test_purchases()
    st.caption(f"The dotted lines mark the return threshold ({cuts['probability']:.2f}) and the spend cutoff "
               f"({cuts['spend']:,.0f} EUR). The dots represent {len(purchases):,} purchases from "
               f"{purchases['customer_id'].nunique():,} distinct customers in test.csv.")
    show_purchase_summary(purchases, predictions, show_actions=True)


# --- Page: batch file -----------------------------------------------------------------------------

def batch_page():
    st.title("Batch file")
    st.caption("A CSV with the test.csv columns. Each row is predicted on its own, from itself, train.csv and "
               "clientes.csv: the rows never use each other.")
    upload = st.file_uploader("Purchases (CSV)", type="csv")
    if upload is None:
        return
    new = pd.read_csv(upload)
    missing = [col for col in ["ID", "customer_id", "purchase_date"] if col not in new.columns]
    if missing:
        st.error(f"The file needs these columns: {', '.join(missing)}.")
        return
    if new.empty:
        st.info("Upload a file with at least one purchase.")
        return
    if new["ID"].isna().any() or not new["ID"].is_unique or new["customer_id"].isna().any():
        st.error("Every purchase needs a unique ID and a customer ID.")
        return
    if pd.to_datetime(new["purchase_date"], errors="coerce").isna().any():
        st.error("Every purchase needs a valid date, for example 2025-08-31.")
        return
    predictions = predict_batch(new, artifacts)
    predictions.insert(1, "customer_id", new["customer_id"].to_numpy())     # same order as the file
    if artifacts["oof"] is not None:
        predictions.insert(3, "percentile", relative_position(predictions["probability"].to_numpy(), artifacts["oof"]).round(1))
    has_spend = artifacts["regression"] is not None
    cols = st.columns(4 if has_spend else 3)
    cols[0].metric("Purchases", len(predictions))
    cols[1].metric("Distinct customers", new["customer_id"].nunique())
    cols[2].metric("Predicted to return", f"{predictions['decision'].mean():.0%}")
    if has_spend:
        cols[3].metric("Mean expected spend", f"{predictions['expected_value'].mean():,.2f} EUR",
                       help="Average probability-weighted spend per purchase over the next 90 days.")
    st.markdown("**By segment**" if has_spend else "**By decision**")
    show_purchase_summary(new, predictions)
    st.markdown("**Every purchase**")
    if has_spend:
        st.caption("In the CSV, spend is the amount if the customer returns. "
                   "expected_value is that amount multiplied by the probability of returning.")
    else:
        predictions = predictions.drop(columns=["spend", "expected_value", "segment"])
    st.dataframe(predictions, hide_index=True, width="stretch", column_config={
        "probability": st.column_config.NumberColumn("Return probability", format="percent"),
        "spend": st.column_config.NumberColumn("Spend if they return", format="%.2f EUR"),
        "expected_value": st.column_config.NumberColumn("Expected spend", format="%.2f EUR"),
    })
    st.download_button("Download the predictions (CSV)", predictions.to_csv(index=False), "predictions.csv",
                       "text/csv", type="primary")
    campaign_planner(predictions.assign(purchase_date=new["purchase_date"].to_numpy()), has_spend)


def campaign_planner(predictions, has_spend):
    """Offer one contact per customer, using independently scored purchases."""
    st.subheader("Campaign planner")
    oof = artifacts["oof"]
    if oof is None:
        st.info("No matching validation data. Train with python main.py or refresh V13 with python scripts/make_oof.py.")
        return
    st.caption("We rank each customer's latest purchase by return probability, lowest first. "
               "For purchases on the same day we use the highest purchase ID.")
    share = st.slider("Customers to contact (%)", min_value=1, max_value=100, value=20, key="contact_share")
    selected, rate, expected = campaign(predictions, oof, share / 100)
    cols = st.columns(3 if has_spend else 2)
    cols[0].metric("Customers selected", f"{len(selected):,} of {predictions['customer_id'].nunique():,}",
                   help="We round the selected number of customers up to the nearest whole person.")
    cols[1].metric("Estimated non-return rate", f"{rate:.0%}")
    if has_spend:
        cols[2].metric("Mean expected spend per customer", f"{selected['expected_value'].mean():,.2f} EUR",
                       help="Average probability-weighted 90-day spend across selected customers.")
    st.markdown(f"About **{expected:,.0f}** of the {len(selected):,} selected customers may not return.")
    st.caption("For each selected customer we use the observed non-return rate for similar scores "
               "in the validation chart. This estimate covers the 90 days after each purchase. "
               "We have no data on how customers respond to an incentive.")
    st.download_button("Download the selected customers (CSV)", campaign_list(selected).to_csv(index=False),
                       f"campaign_{share}pct.csv", "text/csv", key="download_campaign")


# --- Page: about the model ------------------------------------------------------------------------

def about_page():
    st.title("About the model")
    bundle = artifacts["bundle"]
    if info:
        cols = st.columns(4)
        cols[0].metric("F1, validation", f"{info['mean']:.3f}", help="Mean over the time-based folds (nested CV when tuned)")
        cols[1].metric("Spread over the folds", f"± {info['std']:.3f}")
        cols[2].metric("Without the model", f"{info['floor']:.3f}", help="Everyone gets the overall repeat rate")
        cols[3].metric("Threshold", f"{bundle['threshold']:.2f}")
        folds = pd.DataFrame({"fold": [c.replace("fold_", "") for c in info if c.startswith("fold_") and pd.notna(info[c])],
                              "F1": [info[c] for c in info if c.startswith("fold_") and pd.notna(info[c])]})
        st.caption(f"Run {info['run']}: {info['model']}, tuned: {info['tuned']}. F1 per validation fold "
                   f"(later folds are later in time): " + ", ".join(f"{v:.3f}" for v in folds["F1"]) + ".")
    else:
        st.info("The validation scores of this model's run are not in results/runs.csv.")
    if artifacts["regression"] and artifacts["regression"].get("metrics"):
        metrics = artifacts["regression"]["metrics"]
        st.markdown(f"**Spend model:** MAE {metrics.get('MAE', np.nan):,.0f} EUR, RMSE {metrics.get('RMSE', np.nan):,.0f} EUR.")

    st.subheader("Calibration")
    oof = artifacts["oof"]
    if oof is None:
        st.info("No matching validation data. Train with python main.py or refresh V13 with python scripts/make_oof.py.")
    else:
        table = calibration_table(oof, bins=10)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect calibration",
                                 line=dict(color=GREY, dash="dash")))
        fig.add_trace(go.Scatter(x=table["mean_probability"], y=table["returned"], mode="markers+lines+text",
                                 name="model (out of fold)", text=[f"n={n}" for n in table["rows"]],
                                 textposition="top left", textfont=dict(size=10, color=GREY),
                                 marker=dict(color=PRIMARY, size=9), line=dict(color=PRIMARY),
                                 hovertemplate="predicted %{x:.0%}<br>returned %{y:.0%}<br>%{text}<extra></extra>"))
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="Mean predicted probability per group")
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%", title_text="share that really returned")
        fig.update_layout(legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(plot_layout(fig, 420), width="stretch")
        st.caption(f"Run {bundle['run']} · {len(oof):,} validation purchases across {oof['fold'].nunique()} "
                   "time folds. Each purchase was scored by a model fitted on earlier purchases. "
                   "The chart groups similar scores together. Each label shows the number of purchases.")
        st.markdown("Points above the diagonal mean that more customers returned than the model predicted "
                    "for those purchases. The percentile compares a score with all validation purchases. "
                    "A customer with multiple purchases contributes multiple scores.")

    st.subheader("Features used")
    st.write(", ".join(f"`{f}`" for f in bundle["features"]))

    st.subheader("Limits")
    st.markdown(
        "- **Trained on purchases up to 15 Feb 2025.** If a customer's behaviour has changed since, the model "
        "still sees the old pattern.\n"
        "- **A purchase typed here only knows its history from train.csv.** Purchases after 15 Feb 2025 are not "
        "counted, so a customer who has been buying recently looks less active than they are.\n"
        "- **The values computed from train.csv alone (which ends in Feb 2025) exaggerate the recency of later "
        "purchases** (days since the last purchase, purchases and spend in the last 365 days). That is why the "
        "customer history is editable on the New purchase page.\n"
        "- **First purchases are a small part of the training data** (603 of 6,469), so new customers are "
        "predicted less reliably. A customer missing from clientes.csv counts as having no island recorded.\n"
        "- **The form doesn't ask for the tax amounts,** so the tax rate of a typed purchase is filled with the "
        "training median. The probability ranks customers well, but it is not an exact frequency.")


if page == "New purchase":
    new_purchase_page()
elif page == "Batch file":
    batch_page()
else:
    about_page()
