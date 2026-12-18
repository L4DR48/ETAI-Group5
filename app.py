"""
Client interface: will this customer buy again in the next 90 days, and how much?

    streamlit run app.py

The screens only. Every prediction comes from src/client.py, which uses the same code as
predict.py, so a row gets exactly the probability predict.py gives it. Each purchase is
predicted from itself, train.csv and clientes.csv only.
The colours, font and spacing are in .streamlit/config.toml.
"""
import calendar
import os
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from src.artifacts import FILES, MANIFEST, OOF, best_dir
from src.client import (ACTIONS, AT_RISK, EDITABLE_HISTORY, HISTORY_COLUMNS, KEY_ACCOUNT, LOW_PRIORITY, LOW_VALUE,
                        NOT_IN_CUSTOMERS, NOT_RECORDED, add_profiles, at_risk_customers,
                        calibration_table, campaign, campaign_list, category_levels, category_name, check_history,
                        compare_to_train, customer_profiles, customer_purchases, explain_purchase, group_outcomes,
                        history_values, load_artifacts, parse_customer_ids, place_code, predict_batch, predict_one, purchase_outcomes,
                        purchase_summary, relative_position)
from src.data import CATEGORICALS, PROFILE_FEATURES

st.set_page_config(page_title="Repeat purchase predictor", page_icon=":material/storefront:", layout="wide")

# One main colour; green and orange only for return / risk (the same values as .streamlit/config.toml)
PRIMARY, RETURN, RISK, GREY, LIGHT, INK = "#0F766E", "#2E7D32", "#D97706", "#6B7280", "#E5EBEB", "#1F2933"
SAME_CUSTOMER = "#0B4F4A"                        # segment map: darker than PRIMARY, the colour of the other dots
TOO_FEW = "#C5CFD0"                              # bars with too few purchases (Customers page)
DECISIONS = {"Will return": "green", "Won't return": "orange"}
SEGMENT_COLORS = {KEY_ACCOUNT: "green", LOW_VALUE: "green", AT_RISK: "orange", LOW_PRIORITY: "gray"}
# The same groups in the stacked bars, where the two green segments need different shades
STACK_COLORS = {KEY_ACCOUNT: RETURN, LOW_VALUE: "#74B87A", AT_RISK: RISK, LOW_PRIORITY: "#9AA5AB",
                "Will return": RETURN, "Won't return": RISK}

FORM_CATEGORICALS = ["payment_type", "transport_method"]                 # in the form; the rest under "More details"
MORE_CATEGORICALS = [col for col in CATEGORICALS if col not in FORM_CATEGORICALS]
COMPARE_COLUMNS = ["purchase_count_365d", "spend_365d", "prior_purchase_count", "days_since_previous_purchase",
                   "Total a Pagar"]
MISSING = "(not recorded)"                       # a category left empty (shown as "Not recorded", sent as NaN)
SHARES = [10, 20, 30]                            # campaign planner shortcuts (%)
MIN_GROUP = 30                                   # Customers page: groups with fewer purchases are greyed out
NO_VALIDATION = ("This needs the validation data of the model in use. Ask the project team to refresh it "
                 "by restoring the official classifier and validation file from the same commit.")

# What each model input is called on the screens, grouped for About the model
FEATURE_GROUPS = {
    "This purchase": {
        "Total a Pagar": "Purchase total (EUR)", "Total Desc_ Linha": "Line discount (EUR)", "tax_rate": "Tax rate",
        "cost_fraction": "Cost as a share of the sale", "payment_type": "Payment type",
        "transport_method": "Delivery method", "salesperson": "Salesperson", "commercial_zone": "Sales zone",
        "warehouse": "Warehouse", "document_series": "Document series"},
    "Customer profile": {
        "country_or_region": "Country or region", "commercial_region": "Commercial region",
        "island_missing": "Island not recorded"},
    "Customer history": {
        "prior_purchase_count": "Purchases before this one", "prior_total_spend": "Total spent before (EUR)",
        "prior_mean_purchase_value": "Average past purchase (EUR)",
        "prior_std_purchase_value": "Variation of past amounts (EUR)",
        "prior_min_purchase_value": "Smallest past purchase (EUR)",
        "prior_max_purchase_value": "Largest past purchase (EUR)",
        **{f"{kind}_{days}d": label.format(days) for days in (30, 90, 180, 365) for kind, label in
           (("purchase_count", "Purchases in the last {} days"), ("spend", "Spend in the last {} days (EUR)"))},
        "past_repeat_rate": "Past repeat rate",
        "recent_excess": "Recent spend above the usual basket (EUR)",
        "historical_pace": "Lifetime spend per quarter (EUR)"},
    "Timing": {
        "days_since_previous_purchase": "Days since the last purchase", "customer_tenure_days": "Days as a customer",
        "prior_mean_gap_days": "Usual days between purchases",
        "prior_std_gap_days": "Variation of the days between purchases",
        "gap_ratio": "Wait since the last purchase, compared with usual",
        "alignment": "Fit with the customer's usual season", "peak_distance": "Closeness to the seasonal peak",
        "annual_sin": "Annual spending cycle (sine)",
        "annual_cos": "Annual spending cycle (cosine)",
        "purchase_weekday": "Day of the week", "purchase_month_category": "Month"},
}
LABELS = {col: label for group in FEATURE_GROUPS.values() for col, label in group.items()}


# --- Data, loaded once --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the models…")
def cached_artifacts(config, file_versions, local):
    models = load_artifacts(config, local=local)
    if local and not models["bundle"].get("metadata"):
        raise ValueError("This local classifier predates run metadata. Run python main.py first.")
    return models


def get_artifacts():
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    local = "--local" in sys.argv[1:]
    if local:
        paths = [config["output"]["model_path"], config["client"].get("regression_model_path"),
                 config["client"].get("oof_path")]
    else:
        paths = [best_dir(config) / name for name in (*FILES.values(), MANIFEST, OOF)]
    paths.extend(config["data"][key] for key in ("train_path", "customers_path"))
    versions = tuple(os.stat(p).st_mtime_ns if p and os.path.isfile(p) else None for p in paths)
    return config, cached_artifacts(config, versions, local)


@st.cache_data
def test_purchases():
    config, _ = get_artifacts()
    return pd.read_csv(config["data"]["test_path"])


@st.cache_data(show_spinner="Predicting every purchase…", max_entries=5)
def batch_predictions(purchases, run, spend_run):
    """Every row predicted from itself, train.csv and clientes.csv. Cached, so moving the planner's slider
    doesn't predict the file again; `run` and `spend_run` only refresh the cache when a model changes."""
    _, artifacts = get_artifacts()
    return predict_batch(purchases, artifacts)


@st.cache_data(show_spinner="Opening the purchase…", max_entries=50)
def purchase_detail(record, run, spend_run):
    """One row of a batch file, predicted and explained. predict_one completes the row exactly as predict_batch
    does, so the probability is the one in the table."""
    _, artifacts = get_artifacts()
    result = predict_one(record, artifacts)
    return result | {"explanation": explain_purchase(result["row"], artifacts)}


def model_info(bundle):
    """Display scores from the saved model even without a local scoreboard."""
    meta = bundle["metadata"]
    info = dict(meta["scoreboard"], mean=meta["mean"], std=meta["std"])
    if info["std"] is None:
        info["std"] = np.nan
    for i, fold in enumerate(meta["fold_scores"], 1):
        info[f"fold_{i}"] = fold["f1"]
    return info


try:
    config, artifacts = get_artifacts()
except (OSError, ValueError, ImportError) as exc:
    st.error(str(exc))
    st.stop()
history, regression, info = artifacts["history"], artifacts["regression"], model_info(artifacts["bundle"])
RUNS = (artifacts["bundle"].get("run"), (regression or {}).get("run"))


# --- Plain words instead of column names ----------------------------------------------------------

def label_of(feature):
    return LABELS.get(feature, feature.replace("_", " ").capitalize())


def model_name():
    """"random_forest" or "RandomForestClassifier" -> "Random forest"."""
    name = info["model"] if info else type(artifacts["bundle"]["pipeline"][-1]).__name__.replace("Classifier", "")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_", " ").capitalize()


def plain_reason(feature, value, sentence):
    """(text, effect) of one contribution: "Bought 14 times last year (+0.18)" -> that sentence and "+0.18".
    src/client.py writes "column = value" when it has no sentence for a column: here it gets its label."""
    text, effect = sentence.rsplit(" (", 1)
    if text.startswith(f"{feature} = "):
        if feature == "purchase_weekday":
            text = f"Bought on a {calendar.day_name[int(value)]}"
        elif feature == "purchase_month_category":
            text = f"Bought in {calendar.month_name[int(value)]}"
        elif feature in PROFILE_FEATURES:
            text = f"{label_of(feature)} {place_code(value)}"
        elif feature == "island_missing":
            text = "Island not recorded" if int(value) else "Island recorded"
        else:
            number = float(value)
            text = f"{label_of(feature)}: {number:,.0f}" if number.is_integer() else f"{label_of(feature)}: {number:,.2f}"
    elif text.startswith(feature):                                       # "column not recorded"
        text = text.replace(feature, label_of(feature), 1)
    return text, effect.rstrip(")")


def plain_rule(rule):
    """A LIME rule with labels: "purchase_count_365d <= 2.00" -> "Purchases in the last 365 days <= 2.00"."""
    names = sorted(LABELS, key=len, reverse=True)
    return re.sub("|".join(map(re.escape, names)), lambda match: LABELS[match.group()], rule)


# --- Shared look ----------------------------------------------------------------------------------

def show_chart(fig, height, key=None, **layout):
    """Every chart goes through here: same template, margins and colours."""
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=10, b=10),
                      font=dict(color=INK), **layout)
    st.plotly_chart(fig, config={"displayModeBar": False}, key=key)


def card_header(title, icon, help_label=None, help_text=None):
    """The title of a card, with an optional button that opens a longer explanation."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader(title, icon=f":material/{icon}:", width="content", anchor=False)
        if help_text:
            with st.popover(help_label, icon=":material/help:", type="tertiary"):
                st.markdown(help_text)


def page_header(title, subtitle):
    """Title and one line of text on the left, the model in use on the right."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.title(title, width="content", anchor=False)
        with st.popover("Local models" if "--local" in sys.argv[1:] else "Model in use",
                        icon=":material/model_training:", type="tertiary"):
            st.markdown(f"**Repeat model:** {model_name()}")
            if info:
                st.markdown(f"**F1 (validation):** {info['mean']:.3f} ± {info['std']:.3f}")
            st.markdown(f"**Threshold:** {artifacts['bundle']['threshold']:.2f}")
            if regression and regression.get("metrics"):
                metrics = regression["metrics"]
                st.markdown(f"**Spend model:** MAE {metrics.get('MAE', np.nan):,.0f} EUR · "
                            f"RMSE {metrics.get('RMSE', np.nan):,.0f} EUR")
            elif regression is None:
                st.markdown("**Spend model:** not available yet")
    st.markdown(f":gray[{subtitle}]")


def reasons_list(contributions, n):
    """The n strongest reasons: a green arrow raises the prediction, an orange one lowers it."""
    for row in contributions.head(n).itertuples():
        text, effect = plain_reason(row.feature, row.value, row.sentence)
        arrow = ":green[:material/arrow_upward:]" if row.contribution >= 0 else ":orange[:material/arrow_downward:]"
        st.markdown(f"{arrow} {text} :gray[{effect}]")


def pills_column(label, colors):
    """A table column of coloured pills (each cell is a list with one name)."""
    return st.column_config.MultiselectColumn(label, options=list(colors), color=list(colors.values()))


# --- Page: new purchase ---------------------------------------------------------------------------

def category_select(col, levels, container):
    """Selectbox of the training levels of `col`.
    The options are the original train.csv labels, so that is what the model gets; format_func only
    changes what is shown ("Maybe Tomorrow Payment 7" -> "Payment 7")."""
    options = [MISSING] + levels[col]                                    # already sorted by number
    return container.selectbox(label_of(col), options, key=f"f_{col}", persist_state="session",
                               format_func=lambda v: NOT_RECORDED if v == MISSING else category_name(col, v))


def purchase_from_form(customer_id):
    """The purchase typed in the form. Its history is rebuilt from train.csv (src/client.py)."""
    return {"customer_id": customer_id, "purchase_date": st.session_state["f_date"].isoformat(),
            "Total a Pagar": st.session_state["f_total"], "Total Desc_ Linha": st.session_state["f_discount"],
            **{col: st.session_state[key] for col, key in (("Custo", "f_cost"), ("Total Liquido", "f_net"),
                                                                      ("Total Imp_", "f_tax"))
               if st.session_state[key] is not None},
            **{col: (np.nan if st.session_state[f"f_{col}"] == MISSING else st.session_state[f"f_{col}"])
               for col in CATEGORICALS}}


def reset_history():
    """Restore the history from the earlier training purchases."""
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


def customer_card(customer_ids, new_id, first_date, last_date):
    """Who buys and when. Outside the form: the history below is filled from these two, so it must follow
    them at once."""
    with st.container(border=True):
        card_header("Customer", "person")
        kind = st.radio("Customer type", ["Returning", "New"], horizontal=True, key="customer_kind",
                        label_visibility="collapsed", format_func=lambda k: f"{k} customer", persist_state="session")
        columns = st.columns(2)
        if kind == "Returning":
            customer_id = columns[0].selectbox("Customer ID", customer_ids, key="f_customer", persist_state="session",
                                               help="Type to search the customers with past purchases.")
        else:
            customer_id = new_id
            columns[0].text_input("Customer ID", str(new_id), disabled=True, help="A new ID, with no past purchases.")
        columns[1].date_input("Purchase date", key="f_date", persist_state="session",
                              min_value=first_date, max_value=last_date,
                              help="The customer history is counted up to this date. "
                                   f"Between {first_date:%d %b %Y} and {last_date:%d %b %Y}: "
                                   "the history comes from train.csv.")
    return customer_id


def purchase_card(levels):
    with st.container(border=True):
        card_header("This purchase", "shopping_cart")
        columns = st.columns(3)
        columns[0].number_input("Total (EUR)", min_value=0.0, step=10.0, key="f_total", persist_state="session",
                                help="The total to pay (Total a Pagar).")
        for col, container in zip(FORM_CATEGORICALS, columns[1:]):
            category_select(col, levels, container)
        with st.expander("More details"):
            cost, net, tax = st.columns(3)
            cost.number_input("Purchase cost (EUR)", min_value=0.0, value=None, step=0.01,
                              key="f_cost", placeholder="Optional", persist_state="session",
                              help="The company's cost for this purchase (Custo).")
            net.number_input("Net sales value (EUR)", min_value=0.0, value=None, step=0.01,
                             key="f_net", placeholder="Optional", persist_state="session",
                             help="Sales after discounts, before tax (Total Liquido).")
            tax.number_input("Tax (EUR)", min_value=0.0, value=None, step=0.01,
                             key="f_tax", placeholder="Optional", persist_state="session",
                             help="The tax on this purchase (Total Imp_). With the net sales value it gives the tax "
                                  "rate; left blank, the tax rate is the training median.")
            columns = st.columns(2)
            columns[0].number_input("Line discount (EUR)", min_value=0.0, step=1.0, key="f_discount",
                                    persist_state="session", help="The discount on the lines (Total Desc_ Linha).")
            for i, col in enumerate(MORE_CATEGORICALS, start=1):
                category_select(col, levels, columns[i % 2])


def history_card(purchase):
    """The main history columns, filled with what the model would use (from train.csv; for a new customer,
    the values of a first purchase), and editable. Refilled when the customer or the date change."""
    key = (purchase["customer_id"], purchase["purchase_date"])
    if st.session_state.get("history_key") != key:
        values = history_values(purchase, artifacts)
        st.session_state["history_base"] = {col: values[col] for col in EDITABLE_HISTORY}
        st.session_state["history_key"] = key
        reset_history()
    tips = {"days_since_previous_purchase": "If you change this, check the 30, 90 and 180-day numbers too.",
            "spend_365d": "If you change this, the total spend and the average purchase follow.",
            "past_repeat_rate": "Share of past purchases followed by another one within 90 days: 0 = never, 1 = always."}
    with st.container(border=True):
        card_header("Customer history (editable)", "history", "Help",
                    "Filled in from the customer's past purchases, which end on **15 Feb 2025**. "
                    "Include newer purchases in every applicable window and in the lifetime total. Keep recorded purchases.\n\n"
                    "The total spend and the average purchase follow your changes. The usual time between "
                    "purchases and the smallest, largest and spread of past amounts stay as recorded.")
        columns = st.columns(2)
        shorter = st.expander("Last 30, 90 and 180 days").columns(2)
        for i, (col, label) in enumerate(EDITABLE_HISTORY.items()):
            whole = col.startswith("purchase_count_") or col in ("prior_purchase_count", "days_since_previous_purchase")
            short_window = col.endswith(("_30d", "_90d", "_180d"))
            container = shorter if short_window else columns
            side = int(col.startswith("spend_")) if short_window else i % 2
            container[side].number_input(
                label, key=f"h_{col}", step=1.0 if whole else (0.01 if col == "past_repeat_rate" else 10.0),
                format="%.0f" if whole else "%.2f", placeholder="Unknown", help=tips.get(col), persist_state="session")
    return history_edits()


def new_purchase_page():
    levels = category_levels(history)
    customer_ids = sorted(history["customer_id"].dropna().unique().tolist())
    new_id = int(max(customer_ids)) + 1                                  # an ID no train purchase has
    state = st.session_state
    test_dates = pd.to_datetime(test_purchases()["purchase_date"])
    first_date = pd.to_datetime(history["purchase_date"]).min().date()  # the period the models can handle
    last_date = test_dates.max().date()
    defaults = {"customer_kind": "Returning", "f_customer": customer_ids[0], "result": None,
                "f_date": test_dates.min().date(),
                "f_total": float(history["Total a Pagar"].median()), "f_discount": 0.0,
                **{f"f_{col}": history[col].mode()[0] for col in CATEGORICALS}}
    for key, value in defaults.items():
        state.setdefault(key, value)
    # A stored date outside the period (e.g. kept from older data) goes back to the default
    if state["f_date"] is None or not first_date <= state["f_date"] <= last_date:
        state["f_date"] = defaults["f_date"]

    page_header("New purchase", "Will this customer buy again in the next 90 days, and how much would they spend?")
    left, right = st.columns([5, 6], gap="medium")
    with left:
        customer_id = customer_card(customer_ids, new_id, first_date, last_date)
        with st.form("purchase_form", border=False):                     # nothing reruns until Predict is pressed
            purchase_card(levels)
            purchase = purchase_from_form(customer_id)
            edits = history_card(purchase)
            with st.container(horizontal=True):
                submitted = st.form_submit_button("Predict", type="primary", icon=":material/insights:",
                                                  width="stretch", key="predict")
                st.form_submit_button("Reset history", icon=":material/restart_alt:", on_click=reset_history,
                                      key="reset_history", help="Go back to the recorded history.")
    # Clear old results as soon as the purchase, history or model changes.
    inputs = (state["history_key"], state["f_total"], state["f_discount"], state["f_cost"], state["f_net"],
              state["f_tax"],
              tuple(state[f"f_{col}"] for col in CATEGORICALS), tuple(edits.items()), RUNS)
    if state.get("prediction_inputs") != inputs:
        state["result"] = None
        state["prediction_inputs"] = inputs

    with right:
        problems = []
        if submitted and edits:
            problems = check_history(history_values(purchase, artifacts, edits), recorded=state["history_base"])
        if problems:
            state["result"] = None
            st.warning("\n".join(f"- {p[0].upper()}{p[1:]}" for p in problems), icon=":material/edit_note:",
                       title="Not predicted: the history doesn't fit together")
        elif submitted:
            with st.spinner("Predicting…"):
                result = predict_one(purchase, artifacts, edits)
                explanation = explain_purchase(result["row"], artifacts, edits=edits)
            source = "edited" if edits else "first purchase" if result["is_new_customer"] else "from past purchases"
            state["result"] = result | {"explanation": explanation, "source": f"History: {source}"}
            st.toast("Prediction ready", icon=":material/check_circle:")
        if state["result"]:
            show_result(state["result"])
        elif not problems:
            show_empty_state()
    if state["result"]:
        purchases = test_purchases()
        show_tabs(state["result"], purchases, batch_predictions(purchases, *RUNS), "test.csv")
        show_purchase_summary(purchases, batch_predictions(purchases, *RUNS), show_actions=True)


def show_empty_state():
    with st.container(border=True, horizontal_alignment="center"):
        st.space("medium")
        st.markdown("# :primary[:material/insights:]", width="content")
        st.subheader("No prediction yet", width="content", anchor=False)
        st.markdown(":gray[Choose the customer, check the purchase and press **Predict**.]", width="content")
        st.space("medium")


def show_result(result):
    row, probability, threshold = result["row"], result["probability"], result["threshold"]
    decision = "Will return" if result["decision"] else "Won't return"
    color = DECISIONS[decision]
    with st.container(border=True):
        card_header("Prediction", "insights")
        if row["ID"] != -1:                                              # -1 = typed in the form; else a row of a file
            who = f"Purchase {row['ID']} · Customer {row['customer_id']}"
        else:
            who = "New customer" if result["is_new_customer"] else f"Customer {row['customer_id']}"
        total = pd.to_numeric(row["Total a Pagar"], errors="coerce")
        amount = "total not recorded" if pd.isna(total) else f"{total:,.2f} EUR"
        st.markdown(f":gray[{who} · {pd.Timestamp(row['purchase_date']):%d %b %Y} · {amount}]")
        cards = st.columns(3 if result["spend"] is not None else 2)
        cards[0].metric("Probability", f"{probability:.2%}", border=True, help="Chance of buying again within 90 days.")
        cards[1].metric("Decision", f":{color}[{decision}]", border=True,
                        help=f"Will return when the probability is at least {threshold:.2f}.")
        if result["spend"] is not None:
            cards[2].metric("Spend if they return", f"{result['spend']:,.2f} EUR", border=True,
                            help="Estimated spend over the next 90 days, if the customer comes back.")

        # Probability bar on a light track, with the decision threshold as a vertical line
        fig = go.Figure(go.Bar(x=[1], y=[""], orientation="h", width=0.5, marker_color=LIGHT, hoverinfo="skip"))
        fig.add_trace(go.Bar(x=[probability], y=[""], orientation="h", width=0.5,
                             marker_color=RETURN if result["decision"] else RISK,
                             hovertemplate="Probability %{x:.1%}<extra></extra>"))
        fig.add_vline(x=threshold, line_width=3, line_color=INK)
        fig.update_xaxes(range=[0, 1.03], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1], tickformat=".0%", showgrid=False)
        show_chart(fig, 110, barmode="overlay", showlegend=False)
        position = ""
        if artifacts["oof"] is not None:                 # position among honest (out-of-fold) probabilities
            position = f" Higher score than {relative_position(probability, artifacts['oof']):.0f}% of validation purchases."
        st.caption(f"Line = decision threshold ({threshold:.2f}). {result['source']}.{position}")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("What to do", icon=":material/flag:", width="content", anchor=False)
            st.badge(result["segment"] or decision, color=SEGMENT_COLORS.get(result["segment"], color))
        st.markdown(ACTIONS[result["segment"]] if result["segment"]
                    else "No suggested action yet: the spend model is not available.")

    with st.container(border=True):
        st.subheader("Why", icon=":material/lightbulb:", anchor=False,
                     help="The three strongest reasons, and how much each one moves the probability.")
        if result["explanation"] is None:                        # computed once, when Predict was pressed
            st.caption("No explanation available for this model.")
        else:
            reasons_list(result["explanation"]["contributions"], 3)


def show_tabs(result, purchases, predictions, source, history_note=None):
    """The three tabs under a prediction. `purchases` and `predictions`: the file shown in the segment map."""
    tabs = st.tabs([":material/history: Customer history", ":material/lightbulb: Explanation",
                    ":material/scatter_plot: Segment map"])
    with tabs[0]:
        if history_note:
            st.caption(history_note)
        history_tab(result)
    with tabs[1]:
        explanation_tab(result)
    with tabs[2]:
        segment_map(result, purchases, predictions, source)


def history_tab(result):
    row, summary = result["row"], result["history_summary"]
    cards = st.columns(4)
    cards[0].metric("Purchases before", summary["purchases"], border=True)
    cards[1].metric("Last purchase", "none" if summary["last_purchase"] is None else str(summary["last_purchase"]), border=True)
    cards[2].metric("Spend in the last 365 days",
                    f"{summary['spend_365d']:,.0f} EUR" if pd.notna(summary["spend_365d"]) else "unknown", border=True)
    cards[3].metric("Past repeat rate", f"{summary['past_repeat_rate']:.0%}", border=True,
                    help="Edited by you." if "past_repeat_rate" in result["edits"] else
                    f"From {summary['labels_known']} purchases whose 90 days had passed (smoothed towards the average).")
    if result["is_new_customer"]:
        st.info("First purchase: no history yet.", icon=":material/person_add:")
        return
    with st.container(border=True):
        st.markdown("**Past purchases**")
        past = customer_purchases(row["customer_id"], row["purchase_date"], history)
        if past.empty:
            st.caption("This customer has no earlier purchases in train.csv.")
            return
        fig = go.Figure(go.Scatter(x=past["purchase_date"], y=past["Total a Pagar"], mode="markers+lines",
                                   marker=dict(color=PRIMARY, size=7), line=dict(color=LIGHT),
                                   customdata=past[["payment_type", "transport_method"]],
                                   hovertemplate="%{x|%d %b %Y}: %{y:,.0f} EUR<br>%{customdata[0]}, "
                                                 "%{customdata[1]}<extra></extra>"))
        fig.update_yaxes(title_text="Purchase total (EUR)")
        show_chart(fig, 320)


def explanation_tab(result):
    row = result["row"]
    which = "Repeat model"
    if regression:
        which = st.segmented_control("Model", ["Repeat model", "Spend model"], default=which, required=True,
                                     label_visibility="collapsed")
    explanation = (result["explanation"] if which == "Repeat model"
                   else explain_purchase(row, artifacts, model="spend", edits=result["edits"]))
    if explanation is None:
        trainer = "main_regression.py" if which == "Spend model" else "main.py"
        st.info(f"No explanation for this model yet. Ask the team to check the official model from {trainer}.",
                icon=":material/info:")
    else:
        with st.container(border=True):
            st.markdown("**What moved the prediction**")
            if which == "Spend model":
                rule = regression.get("fallback") or {}
                st.caption(f"SHAP and LIME explain the model estimate in {explanation['units']} "
                           "before any spending rule or fallback.")
                if rule.get("weight"):
                    st.caption(f"When positive, {rule['column']} / {rule['divisor']:g} contributes "
                               f"{rule['weight']:.0%} of the final estimate.")
                if explanation["prediction"] <= 0 and rule.get("median") is not None:
                    st.caption("A nonpositive estimate uses the positive spending rule or the training median.")
            chart, reasons = st.columns([3, 2], gap="medium", vertical_alignment="center")
            top = explanation["contributions"].head(8).iloc[::-1]
            fig = go.Figure(go.Waterfall(orientation="h", y=top["feature"].map(label_of), x=top["contribution"],
                                         increasing=dict(marker_color=RETURN), decreasing=dict(marker_color=RISK),
                                         connector=dict(line=dict(color=LIGHT))))
            fig.update_xaxes(title_text="Effect on the probability" if which == "Repeat model" else "Effect on the spend")
            fig.update_yaxes(automargin=True)
            with chart:
                show_chart(fig, 340)
            with reasons:
                reasons_list(explanation["contributions"], 5)
        if explanation.get("lime") is not None:
            rules, r2 = explanation["lime"]
            with st.expander("Second opinion: local rules (LIME)", icon=":material/rule:"):
                st.dataframe(rules.assign(rule=rules["rule"].map(plain_rule)), hide_index=True,
                             column_config={"rule": "Rule", "weight": "Effect"})
                st.caption(f"Fidelity R² = {r2:.2f}")
                if r2 < 0.3:
                    st.warning("The local rules fit this purchase poorly (R² below 0.3): read them with care.")
        elif which == "Spend model":
            st.caption("The local rules (LIME) need the spend model's training sample. Check the official regression model.")
    with st.container(border=True):
        st.markdown("**How this customer compares**")
        percentiles = compare_to_train(row | result["history_values"], history, COMPARE_COLUMNS)
        fig = go.Figure(go.Bar(x=list(percentiles.values()), y=[label_of(col) for col in percentiles], orientation="h",
                               marker_color=PRIMARY, hovertemplate="%{y}: percentile %{x:.0f}<extra></extra>"))
        fig.update_xaxes(range=[0, 100], title_text="Percentile among all past purchases")
        fig.update_yaxes(automargin=True)
        show_chart(fig, 260)


def show_purchase_summary(purchases, predictions, show_actions=False):
    """One row per segment (or per decision, without a spend model)."""
    summary = purchase_summary(purchases, predictions)
    group = summary.index.name
    if show_actions:
        summary["action"] = summary.index.map(ACTIONS)
    summary = summary.reset_index()
    summary[group] = [[name] for name in summary[group]]                 # lists: shown as coloured pills
    st.dataframe(summary, hide_index=True, column_config={
        group: pills_column(group.capitalize(), SEGMENT_COLORS if group == "segment" else DECISIONS),
        "purchases": "Purchases",
        "distinct_customers": st.column_config.NumberColumn(
            "Distinct customers", help="Each customer counts once per group and can appear in several groups."),
        "mean_probability": st.column_config.NumberColumn("Mean probability", format="percent"),
        "mean_expected_spend": st.column_config.NumberColumn(
            "Mean expected spend", format="%,.2f EUR",
            help="Average per purchase. A customer's 90-day forecasts can overlap, so adding them could count "
                 "the same future spending twice."),
        "action": "Suggested action",
    })


def segment_map(result, purchases, predictions, source):
    """This purchase among those of a file: test.csv, or the uploaded one. Not the training rows: the final model
    has seen them and is over-confident on them."""
    threshold = result["threshold"]
    if regression is None:
        with st.container(border=True):
            st.markdown("**Where this purchase stands**")
            fig = go.Figure(go.Histogram(x=predictions["probability"], nbinsx=40, marker_color=PRIMARY))
            fig.add_vline(x=threshold, line_width=2, line_color=INK)
            fig.add_vline(x=result["probability"], line_width=2, line_dash="dash", line_color=INK)
            fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="Probability of returning")
            fig.update_yaxes(title_text="Other purchases")
            show_chart(fig, 340)
            st.caption("Solid line = decision threshold; dashed line = this purchase. "
                       "The segments need the spend model, which is not available yet.")
        return
    cuts = artifacts["cuts"]
    hover = "<br>Return probability %{x:.2%}<br>Spend if they return %{y:,.2f} EUR<extra></extra>"
    row = result["row"]
    points = predictions.assign(customer_id=purchases["customer_id"].to_numpy(),
                                date=pd.to_datetime(purchases["purchase_date"]).to_numpy())
    points = points[points["ID"] != row["ID"]]                           # the star is drawn on its own
    same = points["customer_id"].eq(row["customer_id"])
    if row["ID"] == -1 and result["is_new_customer"]:                    # the form's made-up ID belongs to nobody
        same[:] = False
    own, others = points[same].sort_values(["date", "ID"]), points[~same]
    fig = go.Figure(go.Scatter(x=others["probability"], y=others["spend"], mode="markers",
                               marker=dict(color=PRIMARY, size=6, opacity=0.4), customdata=others[["ID"]],
                               hovertemplate="ID %{customdata[0]}" + hover, name="Other purchases"))
    if len(own):                                                         # joined by a line in date order
        own = own.assign(when=own["date"].dt.strftime("%d %b %Y"))
        own.iloc[-1, own.columns.get_loc("when")] += " (most recent)"
        fig.add_trace(go.Scatter(x=own["probability"], y=own["spend"], mode="lines+markers",
                                 name=f"This customer's other purchases ({source})", line=dict(color=SAME_CUSTOMER, width=1),
                                 marker=dict(color=SAME_CUSTOMER, size=10, line=dict(color="white", width=1.5)),
                                 customdata=own[["ID", "when", "segment"]],
                                 hovertemplate="ID %{customdata[0]} · %{customdata[1]}"
                                               + hover.replace("<extra>", "<br>%{customdata[2]}<extra>")))
    fig.add_trace(go.Scatter(x=[result["probability"]], y=[result["spend"]], mode="markers", name="This purchase",
                             hovertemplate="This purchase" + hover,
                             marker=dict(color=INK, size=18, symbol="star", line=dict(color="white", width=1))))
    fig.add_vline(x=cuts["probability"], line_color=GREY, line_dash="dot")
    fig.add_hline(y=cuts["spend"], line_color=GREY, line_dash="dot")
    fig.update_xaxes(range=[0, 1.02], tickformat=".0%", title_text="Probability of returning")    # room for dots near 100%
    fig.update_yaxes(title_text="Spend if they return (EUR)")
    with st.container(border=True):
        st.markdown("**Where this purchase stands**")
        show_chart(fig, 420, legend=dict(orientation="h", y=1.1))
        mine = (f"This customer has no other purchases in {source}." if own.empty else
                f"Large dark dots: this customer's {len(own):,} other purchase{'s' if len(own) > 1 else ''} in {source}"
                + (", joined in date order." if len(own) > 1 else "."))
        st.caption(f"Star: this purchase. {mine} Small dots: {len(others):,} purchases from other customers ({source}).  \n"
                   f"Dotted lines: return threshold ({cuts['probability']:.2f}) and spend cutoff ({cuts['spend']:,.0f} EUR).")


# --- Page: batch file -----------------------------------------------------------------------------

def read_upload(upload):
    """The uploaded purchases, or None after showing what is wrong with the file."""
    try:
        new = pd.read_csv(upload, dtype={"customer_id": "string"})
    except ValueError:                                                   # empty, not a CSV, or another encoding
        st.error("This file can't be read as a CSV.", icon=":material/error:")
        return None
    missing = [col for col in ["ID", "customer_id", "purchase_date"] if col not in new.columns]
    problem = None
    if missing:
        problem = f"The file needs these columns: {', '.join(missing)}."
    elif new.empty:
        problem = "Upload a file with at least one purchase."
    elif new["ID"].isna().any() or not new["ID"].is_unique or new["customer_id"].isna().any():
        problem = "Every purchase needs a unique ID and a customer ID."
    elif pd.to_datetime(new["purchase_date"], errors="coerce").isna().any():
        problem = "Every purchase needs a valid date, for example 2025-08-31."
    else:
        try:
            new["customer_id"] = parse_customer_ids(new["customer_id"])
        except ValueError as exc:
            problem = str(exc)
    if problem:
        st.error(problem, icon=":material/error:")
        return None
    return new


def forget_batch():
    """Another file: the old purchases go, and the new table key drops the selected row."""
    st.session_state["batch"] = None
    st.session_state["batch_number"] = st.session_state.get("batch_number", 0) + 1


def use_test_file():
    forget_batch()
    st.session_state["batch"] = ("test.csv", test_purchases())
    st.session_state["uploader_number"] = st.session_state.get("uploader_number", 0) + 1     # an empty uploader


def batch_page():
    page_header("Batch file", "Predict many purchases at once, then choose which customers to contact.")
    state = st.session_state
    with st.container(border=True):
        card_header("Upload purchases", "upload_file")
        uploader, button = st.columns([4, 1], gap="medium", vertical_alignment="center")
        upload = uploader.file_uploader("Purchases (CSV)", type="csv", label_visibility="collapsed", on_change=forget_batch,
                                        key=f"batch_upload_{state.get('uploader_number', 0)}")
        button.button("Use test.csv", icon=":material/dataset:", on_click=use_test_file, key="use_test", width="stretch")
        if upload is not None:
            new = read_upload(upload)
            state["batch"] = None if new is None else ("this file", new)
            if new is None:
                return
        if not state.get("batch"):
            st.markdown("One row per purchase, with the same columns as `test.csv`. "
                        "**ID**, a numeric **customer_id** and **purchase_date** are required. For example:")
            example = ["ID", "customer_id", "purchase_date", "Total a Pagar", "payment_type", "transport_method"]
            st.dataframe(test_purchases()[example].head(3), hide_index=True, column_config={
                col: st.column_config.NumberColumn(format="%d") for col in ("ID", "customer_id")})
            st.caption("Each row is predicted on its own: the rows never use each other.")
            return
        source, new = state["batch"]                                     # kept when the page changes
        if upload is None:
            st.caption(f"Showing {'test.csv' if source == 'test.csv' else 'your last file'}: {len(new):,} purchases.")
    predictions = batch_predictions(new, *RUNS)
    predictions.insert(1, "customer_id", new["customer_id"].to_numpy())     # same order as the file
    if artifacts["oof"] is not None:
        predictions.insert(3, "percentile", relative_position(predictions["probability"].to_numpy(), artifacts["oof"]).round(1))
    has_spend = regression is not None

    cards = st.columns(4 if has_spend else 3)
    cards[0].metric("Purchases", len(predictions), border=True, icon=":material/shopping_cart:")
    cards[1].metric("Distinct customers", new["customer_id"].nunique(), border=True, icon=":material/group:")
    cards[2].metric("Predicted to return", f"{predictions['decision'].mean():.0%}", border=True, icon=":material/autorenew:")
    if has_spend:
        cards[3].metric("Mean expected spend", f"{predictions['expected_value'].mean():,.2f} EUR", border=True,
                        icon=":material/euro:",
                        help="Average per purchase over the next 90 days: spend if they return × probability of returning.")
    with st.container(border=True):
        card_header("By segment" if has_spend else "By decision", "donut_small")
        show_purchase_summary(new, predictions)
    if not has_spend:
        predictions = predictions.drop(columns=["spend", "expected_value", "segment"])
    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader("Every purchase", icon=":material/table_rows:", width="content", anchor=False)
            st.download_button("Download predictions (CSV)", predictions.to_csv(index=False), "predictions.csv",
                               "text/csv", icon=":material/download:", on_click="ignore")
        selected = purchases_table(predictions)
        if selected is None:
            st.info("Click a purchase in the table to see its details (the box on the left of its row).", icon=":material/touch_app:")
    if selected is not None:
        batch_detail(new, predictions, selected, source)
    campaign_planner(predictions.assign(purchase_date=new["purchase_date"].to_numpy()), has_spend)


def batch_detail(new, predictions, position, source):
    """The selected purchase, with the same cards and tabs as the New purchase page."""
    result = purchase_detail(new.to_dict("records")[position], *RUNS)
    if all(col in new for col in HISTORY_COLUMNS):                       # the rule of complete_purchase
        where = "from the file"
        note = ("The history comes from the file's own history columns, cleaned as in training. "
                "The chart only shows the purchases in train.csv, so it can have fewer.")
    else:
        where = "rebuilt from train.csv"
        note = "The file doesn't have all the history columns, so the history was rebuilt from train.csv."
    st.subheader("Selected purchase", icon=":material/search:", anchor=False)
    show_result(result | {"source": f"History: {where}"})
    show_tabs(result, new, predictions, source, note)


def purchases_table(predictions):
    """The predictions on screen (the download keeps the plain values). Returns the position of the selected row."""
    view = predictions.assign(decision=[["Will return"] if d else ["Won't return"] for d in predictions["decision"]])
    if "segment" in view:
        view["segment"] = [[name] if name else [] for name in view["segment"]]
    event = st.dataframe(view, hide_index=True, on_select="rerun", selection_mode="single-row",
                         key=f"purchases_{st.session_state.get('batch_number', 0)}", column_config={
        "ID": st.column_config.NumberColumn("Purchase ID", format="%d"),
        "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"),
        "probability": st.column_config.ProgressColumn("Return probability", format="percent", min_value=0, max_value=1,
                                                       color="primary"),
        "percentile": st.column_config.NumberColumn("Percentile", format="%.1f",
                                                    help="Share of validation purchases with a lower score."),
        "decision": pills_column("Decision", DECISIONS),
        "spend": st.column_config.NumberColumn("Spend if they return", format="%,.2f EUR"),
        "expected_value": st.column_config.NumberColumn("Expected spend", format="%,.2f EUR",
                                                        help="Spend if they return × probability of returning."),
        "segment": pills_column("Segment", SEGMENT_COLORS),
    })
    return event.selection.rows[0] if event.selection.rows else None


def use_share_shortcut():
    if st.session_state["share_shortcut"]:
        st.session_state["contact_share"] = st.session_state["share_shortcut"]


def campaign_planner(predictions, has_spend):
    """Offer one contact per customer, using independently scored purchases."""
    with st.container(border=True):
        card_header("Campaign planner", "campaign", "How it works",
                    "We take each customer's latest purchase and start with the customers **least likely to "
                    "return**. For purchases on the same day we use the highest purchase ID.\n\n"
                    "The number who may not return comes from the validation data: how often customers with "
                    "similar scores did not come back in the 90 days after their purchase.\n\n"
                    "We have no data on how customers respond to an incentive.")
        oof = artifacts["oof"]
        if oof is None:
            st.info(NO_VALIDATION, icon=":material/info:")
            return
        # The slider holds the share; the shortcuts only move it
        state = st.session_state
        state.setdefault("contact_share", 20)
        state["share_shortcut"] = state["contact_share"] if state["contact_share"] in SHARES else None
        shortcuts, slider = st.columns([1, 3], gap="medium", vertical_alignment="bottom")
        shortcuts.segmented_control("Quick choice", SHARES, key="share_shortcut", on_change=use_share_shortcut,
                                    format_func=lambda s: f"{s}%")
        share = slider.slider("Customers to contact (%)", min_value=1, max_value=100, key="contact_share")
        selected, rate, expected = campaign(predictions, oof, share / 100)
        cards = st.columns(3 if has_spend else 2)
        cards[0].metric("Customers selected", f"{len(selected):,} of {predictions['customer_id'].nunique():,}",
                        border=True, help="Rounded up to a whole customer.")
        cards[1].metric("Estimated non-return rate", f"{rate:.0%}", border=True,
                        help="From validation purchases with similar scores.")
        if has_spend:
            cards[2].metric("Mean expected spend per customer", f"{selected['expected_value'].mean():,.2f} EUR", border=True,
                            help="Average over the selected customers: spend if they return × probability of returning.")
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(f"About **{expected:,.0f}** of the {len(selected):,} selected customers may not return.",
                        width="content")
            st.download_button("Download selected customers (CSV)", campaign_list(selected).to_csv(index=False),
                               f"campaign_{share}pct.csv", "text/csv", key="download_campaign", type="primary",
                               icon=":material/download:", on_click="ignore")


# --- Page: customers ------------------------------------------------------------------------------

@st.cache_data(show_spinner="Joining the customers and their purchases…")
def customer_tables(run, spend_run):
    """clientes.csv (one row per customer), and the train.csv outcomes and test.csv predictions (one row per
    purchase) with their customer's profile. Not the training predictions: the model has seen those rows."""
    _, artifacts = get_artifacts()
    profiles = customer_profiles(artifacts["customers"])
    purchases = test_purchases()
    predicted = batch_predictions(purchases, run, spend_run).assign(
        customer_id=purchases["customer_id"].to_numpy(), purchase_date=purchases["purchase_date"].to_numpy())
    return profiles, add_profiles(purchase_outcomes(artifacts["history"]), profiles), add_profiles(predicted, profiles)


def customer_filters(tables):
    """The country and region filters, and the three tables with only the chosen customers (none chosen = all)."""
    with st.container(border=True):
        for column, label, container in zip(["country", "region"], ["Country", "Commercial region"], st.columns(2)):
            counts = tables[0][column].value_counts()                    # customers per place, largest first
            places = list(counts.index)
            if any(table[column].eq(NOT_IN_CUSTOMERS).any() for table in tables[1:]):
                places.append(NOT_IN_CUSTOMERS)
            key = f"c_{column}"
            # A region chosen before may not exist in the country chosen now
            st.session_state[key] = [place for place in st.session_state.get(key, []) if place in places]
            chosen = container.multiselect(label, places, key=key, placeholder="All", persist_state="session",
                                           format_func=lambda place, n=counts: f"{place} ({n.get(place, 0):,})",
                                           help="In brackets: number of customers.")
            if chosen:
                tables = [table[table[column].isin(chosen)] for table in tables]
    return tables


def group_bars(key, groups, values, text, hover, colors=PRIMARY, line=None, vertical=False):
    """One bar per group: its value at the end, the numbers behind it on hover. `line`: a dashed reference."""
    x, y = (groups, values) if vertical else (values, groups)
    fig = go.Figure(go.Bar(x=x, y=y, orientation="v" if vertical else "h", width=0.65, hovertext=hover,
                           marker=dict(color=colors, cornerradius=4), hovertemplate="%{hovertext}<extra></extra>",
                           text=text if line is None else None, textposition="outside", cliponaxis=False))
    names = dict(type="category", title_text=None, showgrid=False)
    amounts = dict(visible=False, range=[0, 1.2 * (max([*values, line or 0]) or 1)])    # every bar has its value
    if vertical:
        fig.update_layout(xaxis=names, yaxis=amounts)
    else:
        fig.update_layout(yaxis=names | dict(autorange="reversed", automargin=True), xaxis=amounts)
        if line is not None:
            fig.add_vline(x=line, line_width=1.5, line_dash="dash", line_color=GREY)
            for group, value, label in zip(groups, values, text):       # on white, so the line does not cross them
                fig.add_annotation(x=value, y=group, text=label, showarrow=False, xanchor="left", xshift=3,
                                   bgcolor="white", borderpad=1, font_size=11)
    show_chart(fig, 300 if vertical else 50 + 30 * len(groups), key=key, showlegend=False)


def who_section(profiles):
    with st.container(border=True):
        card_header("Who are our customers", "groups")
        if profiles.empty:
            st.info("None of these customers is in clientes.csv.", icon=":material/info:")
            return
        charts = [("country", "Customers by country"), ("since", "Customers by first year"),
                  ("region", "Top 10 commercial regions"), ("island", "Customers by island")]
        for row in (charts[:2], charts[2:]):
            for (column, title), container in zip(row, st.columns(2, gap="medium")):
                counts = profiles[column].value_counts()
                counts = counts.sort_index() if column == "since" else counts.head(10) if column == "region" else counts
                names = [str(name) for name in counts.index]
                with container:
                    st.markdown(f"**{title}**")
                    group_bars(f"who_{column}", names, counts.to_list(), [f"{n:,}" for n in counts],
                               [f"{name}: {n:,} customers ({n / len(profiles):.1%})" for name, n in zip(names, counts)],
                               vertical=column == "since")


def outcome_charts(past, column, top=None):
    """Repeat rate and mean spend of the returners, for each group of `column`."""
    table = group_outcomes(past, column)
    table = table.sort_index() if column == "since" else table.head(top) if top else table
    people = [f"{row.purchases:,} purchases from {row.customers:,} customers" for row in table.itertuples()]
    rate, spend = st.columns(2, gap="medium")
    with rate:
        average = past["returned"].mean()
        st.markdown(f"**Repeat rate** :gray[· average {average:.0%} (dashed line)]")
        group_bars(f"rate_{column}", [f"{row.Index} ({row.purchases:,})" for row in table.itertuples()],
                   table["repeat_rate"].to_list(), [f"{v:.0%}" for v in table["repeat_rate"]],
                   [f"{name}: {v:.1%} came back within 90 days<br>{n}"
                    for name, v, n in zip(table.index, table["repeat_rate"], people)],
                   colors=[PRIMARY if n >= MIN_GROUP else TOO_FEW for n in table["purchases"]], line=average)
    with spend:
        average = past["spend"].mean()
        if pd.isna(average):
            st.markdown("**Mean spend of those who returned**")
            st.caption("Nobody in this selection returned with a known spend.")
            return
        st.markdown(f"**Mean spend of those who returned** :gray[· average {average:,.0f} EUR (dashed line)]")
        group_bars(f"spend_{column}", [f"{row.Index} ({row.spend_known:,})" for row in table.itertuples()],
                   table["mean_spend"].fillna(0).to_list(),
                   ["no returns" if pd.isna(v) else f"{v:,.0f} EUR" for v in table["mean_spend"]],
                   [f"{name}: {known:,} purchases followed by a known spend<br>{n} in total"
                    for name, known, n in zip(table.index, table["spend_known"], people)],
                   colors=[PRIMARY if n >= MIN_GROUP else TOO_FEW for n in table["spend_known"]], line=average)


def behaviour_section(past):
    with st.container(border=True):
        card_header("How they behaved", "history", "How to read this",
                    "From the past purchases (train.csv): did the customer buy again within 90 days, and how much "
                    "did they spend then?\n\nEvery purchase counts once, so a few frequent customers weigh a lot. "
                    "Hover over a bar to see how many customers are behind it.")
        if past.empty:
            st.info("These customers have no past purchases.", icon=":material/info:")
            return
        tabs = st.tabs(["By country", "By first year as a customer", "By commercial region (top 10)"])
        for tab, column, top in zip(tabs, ["country", "since", "region"], [None, None, 10]):
            with tab:
                outcome_charts(past, column, top)
        st.caption(f"In brackets: the purchases behind each number. Grey bars have fewer than {MIN_GROUP}, "
                   "too few to draw conclusions.")


def prediction_charts(predicted, column):
    """Share of each segment (or of each decision, without a spend model) and mean probability per group."""
    groups = predicted.groupby(column)
    table = groups.agg(purchases=("ID", "size"), customers=("customer_id", "nunique"), probability=("probability", "mean"))
    table = table.sort_values("purchases", ascending=False, kind="stable").head(10)
    names = [f"{row.Index} ({row.purchases:,})" for row in table.itertuples()]
    people = [f"{row.purchases:,} purchases from {row.customers:,} customers" for row in table.itertuples()]
    kind = (predicted["segment"] if regression else predicted["decision"].map({True: "Will return", False: "Won't return"}))
    shares = pd.crosstab(predicted[column], kind, normalize="index").reindex(table.index)
    segments, probability = st.columns(2, gap="medium")
    with segments:
        st.markdown("**Share of each segment**" if regression else "**Predicted to return**")
        fig = go.Figure()
        for name in [name for name in STACK_COLORS if name in shares]:
            fig.add_trace(go.Bar(
                x=shares[name], y=names, orientation="h", width=0.65, name=name.split(":")[0],
                marker=dict(color=STACK_COLORS[name], line=dict(color="white", width=2),
                            opacity=[1 if n >= MIN_GROUP else 0.35 for n in table["purchases"]]),
                text=[f"{v:.0%}" if v >= 0.08 else "" for v in shares[name]], textposition="inside", textangle=0,
                insidetextanchor="middle", insidetextfont=dict(
                    color=["white" if STACK_COLORS[name] == RETURN and n >= MIN_GROUP else INK for n in table["purchases"]]),
                hovertext=[f"{place}: {v:.1%} {name}<br>{n}" for place, v, n in zip(table.index, shares[name], people)],
                hovertemplate="%{hovertext}<extra></extra>"))
        fig.update_layout(xaxis=dict(visible=False, range=[0, 1]),
                          yaxis=dict(type="category", autorange="reversed", automargin=True, showgrid=False))
        show_chart(fig, 100 + 30 * len(table), key=f"segments_{column}", barmode="stack",
                   legend=dict(orientation="h", y=0, yanchor="top", x=0, traceorder="normal"))
    with probability:
        threshold = artifacts["bundle"]["threshold"]
        st.markdown(f"**Mean probability of returning** :gray[· threshold {threshold:.2f} (dashed line)]")
        group_bars(f"probability_{column}", names, table["probability"].to_list(), [f"{v:.0%}" for v in table["probability"]],
                   [f"{place}: {v:.1%} on average<br>{n}" for place, v, n in zip(table.index, table["probability"], people)],
                   colors=[PRIMARY if n >= MIN_GROUP else TOO_FEW for n in table["purchases"]], line=threshold)


def at_risk_list(predicted, column):
    """The customers to contact, for one group of the charts above or for all of them."""
    risky = at_risk_customers(predicted)
    st.markdown(f"**Customers at risk** :gray[· {ACTIONS[AT_RISK]}]")
    if risky.empty:
        st.caption("No customer at risk in this selection.")
        return
    counts = risky[column].value_counts()
    key = f"c_risk_{column}"
    if st.session_state.get(key) not in counts.index:                    # not in the chosen filters any more
        st.session_state[key] = "All"
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom"):
        place = st.selectbox(label_of(column), ["All", *counts.index], key=key, width=260,
                             format_func=lambda p: f"{p} ({counts.get(p, len(risky)):,})")
        risky = risky if place == "All" else risky[risky[column] == place]
        table = risky[["customer_id", "country", "region", "ID", "purchase_date", "probability", "spend"]]
        st.download_button("Download customers at risk (CSV)", table.to_csv(index=False),
                           f"at_risk_{place.lower().replace(' ', '_')}.csv", "text/csv", key="download_at_risk",
                           type="primary", icon=":material/download:", on_click="ignore")
    st.dataframe(table, hide_index=True, column_config={
        "customer_id": st.column_config.NumberColumn("Customer ID", format="%d"), "country": "Country", "region": "Region",
        "ID": st.column_config.NumberColumn("Latest purchase ID", format="%d"), "purchase_date": "Purchase date",
        "probability": st.column_config.ProgressColumn("Return probability", format="percent", min_value=0, max_value=1,
                                                       color="primary"),
        "spend": st.column_config.NumberColumn("Spend if they return", format="%,.2f EUR")})
    st.caption("One row per customer, from their latest purchase.")


def predictions_section(predicted):
    with st.container(border=True):
        card_header("What the model predicts", "insights")
        if predicted.empty:
            st.info("These customers have no purchases to predict.", icon=":material/info:")
            return
        by = st.segmented_control("Group by", ["Country", "Commercial region"], default="Country", required=True,
                                  key="c_group", label_visibility="collapsed", persist_state="session")
        column = "country" if by == "Country" else "region"
        prediction_charts(predicted, column)
        st.caption(f"In brackets: the purchases of test.csv in each group (the 10 largest). Groups with fewer than {MIN_GROUP} "
                   "are faded or grey, too few to draw conclusions.")
        if regression:
            at_risk_list(predicted, column)
        else:
            st.caption("The segments and the customers at risk need the spend model, which is not available yet.")


def customers_page():
    page_header("Customers", "Who our customers are, how they behaved and what the model expects from them.")
    profiles, past, predicted = customer_filters(customer_tables(*RUNS))
    cards = st.columns(4)
    known = len(profiles) > 0
    cards[0].metric("Customers", f"{len(profiles):,}", border=True, icon=":material/group:",
                    help=f"In clientes.csv. {past['customer_id'].nunique():,} of them have past purchases.")
    cards[1].metric("Countries", profiles["country"].nunique(), border=True, icon=":material/public:")
    cards[2].metric("Island recorded", f"{profiles['island'].ne(NOT_RECORDED).mean():.0%}" if known else "–", border=True,
                    icon=":material/location_on:", help="Share of customers with an island in their address.")
    cards[3].metric("Median first year", f"{profiles['since'].median():.0f}" if known else "–", border=True,
                    icon=":material/calendar_month:", help="Half of the customers joined in this year or before.")
    who_section(profiles)
    behaviour_section(past)
    predictions_section(predicted)
    profile_inputs = [label_of(col) for col in FEATURE_GROUPS["Customer profile"]
                      if col in artifacts["bundle"]["features"]]
    if profile_inputs:
        st.caption(":material/info: Customer fields used to predict a return — " + ", ".join(profile_inputs) + ".")


# --- Page: about the model ------------------------------------------------------------------------

def dropped_columns(model):
    """The inputs the saved pipeline removes in its first step (near-duplicates, drop_correlated)."""
    if not model:
        return []
    step = model["pipeline"].named_steps["prep"].named_steps.get("drop_correlated")
    return list((getattr(step, "kw_args", None) or {}).get("columns") or [])


@st.cache_data
def near_copy(column, candidates):
    """The model input most correlated with `column` in train.csv (|Spearman|), the reason it was removed."""
    numeric = [col for col in candidates if col != column and col in history.columns
               and pd.api.types.is_numeric_dtype(history[col])]
    if not numeric:
        return None
    return history[numeric].corrwith(history[column], method="spearman").abs().idxmax()


def plain_label(col):
    return re.sub(r" \(EUR\)$", "", label_of(col))


def spend_scores(model):
    """The spend model's validation scores, all read from its saved metadata."""
    metrics, meta = model["metrics"], model.get("metadata") or {}
    board, rmse = meta.get("scoreboard") or {}, (meta.get("metrics") or {}).get("rmse") or {}
    rule = ((meta.get("config") or {}).get("regression") or {}).get("rule") or {"column": "spend_365d", "divisor": 4}
    rule_name = f"{rule['column']} / {rule['divisor']}"
    st.subheader("How much would they spend?", icon=":material/euro:", anchor=False)
    cards = st.columns(5)
    cards[0].metric("Average error (MAE)", f"{metrics.get('MAE', np.nan):,.0f} EUR", border=True)
    cards[1].metric("Error that weighs large misses more (RMSE)", f"{metrics.get('RMSE', np.nan):,.0f} EUR",
                    border=True)
    cards[2].metric("R²", f"{metrics.get('R2', np.nan):.3f}", border=True,
                    help="Share of the differences in spend between customers that the model explains (1 = all).")
    cards[3].metric("Spread over the folds", f"± {rmse.get('std', np.nan):,.0f} EUR", border=True,
                    help="How much the RMSE changes between periods.")
    cards[4].metric("Without the model", f"{board.get('rule', np.nan):,.0f} EUR", border=True,
                    help=f"RMSE of the rule {rule_name}. Predicting the mean spend for everyone gives "
                         f"{board.get('floor', np.nan):,.0f} EUR.")
    folds = [fold["rmse"] for fold in meta.get("fold_scores") or [] if pd.notna(fold.get("rmse"))]
    name = str(meta.get("model") or board.get("model") or "").replace("_", " ").capitalize()
    st.caption(f"Run {model.get('run', '?')} · {name} · tuned: {'yes' if board.get('tuned') else 'no'} · "
               f"RMSE per period, oldest first: {', '.join(f'{v:,.0f}' for v in folds)} EUR · "
               "measured on customers who returned")


def about_page():
    page_header("About the model", "How good the predictions are, what they use and where to be careful.")
    bundle = artifacts["bundle"]
    st.subheader("Will the customer return?", icon=":material/autorenew:", anchor=False)
    if info:
        cards = st.columns(4)
        cards[0].metric("F1, validation", f"{info['mean']:.3f}", border=True,
                        help="Balance between finding the customers who return and being right about them "
                             "(1 = perfect). Mean over the time-based folds (nested CV when tuned).")
        cards[1].metric("Spread over the folds", f"± {info['std']:.3f}", border=True, help="How much F1 changes between periods.")
        cards[2].metric("Without the model", f"{info['floor']:.3f}", border=True, help="F1 if everyone gets the overall repeat rate.")
        cards[3].metric("Threshold", f"{bundle['threshold']:.2f}", border=True,
                        help="From this probability on, we say the customer will return.")
        folds = [info[c] for c in info if c.startswith("fold_") and pd.notna(info[c])]
        st.caption(f"Run {info['run']} · {model_name()} · tuned: {'yes' if info['tuned'] else 'no'} · "
                   f"F1 per period, oldest first: {', '.join(f'{v:.3f}' for v in folds)}")
    else:
        st.info("The validation scores of this model's run are not in results/runs.csv.", icon=":material/info:")
    if regression and regression.get("metrics"):
        spend_scores(regression)

    with st.container(border=True):
        card_header("Can you trust the probabilities?", "verified", "How to read this",
                    "Each point groups validation purchases with similar scores; *n* is how many. "
                    "Each purchase was scored by a model fitted on earlier purchases.\n\n"
                    "On the dashed line, the prediction matches what happened. **Above** it, more customers "
                    "returned than predicted.\n\n"
                    "A customer with several purchases counts several times.")
        oof = artifacts["oof"]
        if oof is None:
            st.info(NO_VALIDATION, icon=":material/info:")
        else:
            table = calibration_table(oof, bins=10)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect match",
                                     line=dict(color=GREY, dash="dash")))
            fig.add_trace(go.Scatter(x=table["mean_probability"], y=table["returned"], mode="markers+lines+text",
                                     name="Our model", text=[f"n={n}" for n in table["rows"]],
                                     textposition="top left", textfont=dict(size=10, color=GREY),
                                     marker=dict(color=PRIMARY, size=9), line=dict(color=PRIMARY),
                                     hovertemplate="Predicted %{x:.0%}<br>Returned %{y:.0%}<br>%{text}<extra></extra>"))
            fig.update_xaxes(range=[0, 1], tickformat=".0%", title_text="Predicted probability")
            fig.update_yaxes(range=[0, 1.05], tickformat=".0%", title_text="Customers who really returned")
            show_chart(fig, 400, legend=dict(orientation="h", y=1.1))
            st.caption(f"Run {bundle['run']} · {len(oof):,} validation purchases across {oof['fold'].nunique()} time folds")

    left, right = st.columns(2, gap="medium")
    with left.container(border=True, height="stretch"):
        card_header("What the model looks at", "checklist")
        repeat_dropped, spend_dropped = dropped_columns(bundle), dropped_columns(regression)
        repeat = [col for col in bundle["features"] if col not in repeat_dropped]
        spend = [col for col in (regression or {}).get("features") or [] if col not in spend_dropped]
        used = list(dict.fromkeys(repeat + spend))
        groups = {name: [col for col in group if col in used] for name, group in FEATURE_GROUPS.items()}
        groups["Other"] = [col for col in used if col not in LABELS]

        def badge(col):
            if not spend or (col in repeat and col in spend):
                return f":gray-badge[{label_of(col)}]"
            return f":blue-badge[{label_of(col)} · repeat]" if col in repeat else f":orange-badge[{label_of(col)} · spend]"

        if spend:
            st.caption("Untagged inputs feed both models. **repeat**: only the return model; "
                       "**spend**: only the spend model.")
        for name, columns in groups.items():
            if columns:
                st.markdown(f"**{name}**")
                st.markdown(" ".join(badge(col) for col in columns))
        for col in dict.fromkeys(repeat_dropped + spend_dropped):
            if col not in history.columns:
                continue
            both = regression is not None and col in repeat_dropped and col in spend_dropped
            which = "both models" if both else ("the return model" if col in repeat_dropped else "the spend model")
            twin = near_copy(col, tuple(used))
            reason = (f"it is almost a copy of {plain_label(twin)[0].lower() + plain_label(twin)[1:]}" if twin
                      else "it is almost a copy of another input")
            st.caption(f"{plain_label(col)} is removed by {which}: {reason}.")
    with right.container(border=True, height="stretch"):
        card_header("Where to be careful", "warning")
        st.markdown(
            "- **Purchases up to 15 Feb 2025.** The model learnt from these. If a customer has changed since, it "
            "still sees the old pattern.\n"
            "- **Recent buyers can look inactive.** A purchase typed here only knows the history up to that date, so "
            "the days since the last purchase look too long and the last 365 days too quiet. Correct the customer "
            "history on the New purchase page.\n"
            "- **New customers are harder.** First purchases are only 603 of the 6,469 training purchases.\n"
            "- **Some details are filled in.** Without the tax and the net sales value, the tax rate is the training "
            "median. For customers outside the lookup, geography is missing and the island counts as unrecorded.\n"
            "- **A blank purchase cost counts as a cost share of 0.** Fill in the cost (and the net sales value) "
            "under More details when you know it.\n"
            "- **Good for ranking, not exact.** Use the probability to compare customers, not as an exact frequency.")


# --- Navigation -----------------------------------------------------------------------------------

LOGO = f"""<svg xmlns="http://www.w3.org/2000/svg" width="236" height="28" viewBox="0 0 236 28">
<rect width="28" height="28" rx="8" fill="{PRIMARY}"/>
<path d="M8 15a6 6 0 0 1 10.6-3.9M20 13a6 6 0 0 1-10.6 3.9M18.8 7.6v3.7h-3.7M9.2 20.4v-3.7h3.7" fill="none"
 stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
<text x="38" y="19.5" font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="15.5" font-weight="600"
 fill="{INK}">Repeat purchase predictor</text></svg>"""
st.logo(LOGO, size="large")
st.navigation([
    st.Page(new_purchase_page, title="New purchase", icon=":material/person_search:", default=True),
    st.Page(batch_page, title="Batch file", icon=":material/table_view:", url_path="batch-file"),
    st.Page(customers_page, title="Customers", icon=":material/groups:", url_path="customers"),
    st.Page(about_page, title="About the model", icon=":material/info:", url_path="about"),
], position="top").run()
