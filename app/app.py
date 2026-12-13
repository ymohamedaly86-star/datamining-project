"""Streamlit application for the E-Commerce Purchase Prediction project.

Every number, chart and prediction in this app comes from the trained models
and result files created by the notebook (models/ and reports/).

Run from the project folder:
    streamlit run app/app.py
"""

import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# Local .env (never committed). load_dotenv does nothing if the file is missing.
load_dotenv(BASE_DIR / ".env")

# Shared helpers (same logic used for the demo scenarios in docs/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import (  # noqa: E402
    make_session, purchase_probability, cluster_segment,
)

st.set_page_config(page_title="E-Commerce Purchase Prediction",
                   layout="wide")

DEFAULT_MODEL = "openai/gpt-4o-mini"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def openrouter_setting(name):
    """Read a local environment variable or a root-level Community Cloud secret."""
    value = os.getenv(name)
    if value is None:
        try:
            value = st.secrets.get(name, "")
        except StreamlitSecretNotFoundError:
            return ""
    return str(value).strip()


API_KEY = openrouter_setting("OPENROUTER_API_KEY")
if API_KEY == "PASTE_YOUR_OPENROUTER_API_KEY_HERE":
    API_KEY = ""
MODEL_NAME = openrouter_setting("OPENROUTER_MODEL")
if not MODEL_NAME or MODEL_NAME == "YOUR_SUPPORTED_OPENROUTER_MODEL_ID":
    MODEL_NAME = DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_models():
    purchase_model = joblib.load(MODEL_DIR / "best_purchase_model.joblib")
    cluster_model = joblib.load(MODEL_DIR / "clustering_model.joblib")
    return purchase_model, cluster_model


@st.cache_data
def load_table(path):
    return pd.read_csv(path)


metadata = load_json(MODEL_DIR / "model_metadata.json")
insights = load_json(REPORT_DIR / "project_insights.json")
assistant_context = load_json(REPORT_DIR / "assistant_context.json")
feature_importance = load_table(REPORT_DIR / "feature_importance.csv")
model_comparison = load_table(REPORT_DIR / "model_comparison.csv")
session_data = load_table(BASE_DIR / "data" / "online_shoppers_intention.csv")

try:
    purchase_model, cluster_model = load_models()
except Exception as error:  # missing or unreadable model files
    st.error(f"Could not load the saved models: {error}\n\n"
             "Please run the notebook once to create models/*.joblib.")
    st.stop()

FEATURES = metadata["features"]
NUMERIC = FEATURES["numeric"]
CATEGORICAL = FEATURES["categorical"]
DEFAULTS = metadata["input_defaults"]
RANGES = metadata["input_ranges"]
ALLOWED = metadata["allowed_values"]
CLUSTER_FEATURES = metadata["clustering"]["features_used"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_session(overrides=None):
    """Build one valid session row from the training defaults + changes."""
    return make_session(DEFAULTS, NUMERIC, CATEGORICAL, overrides)


def segment_of(session_df):
    """Cluster id and readable segment name for one session."""
    return cluster_segment(cluster_model, metadata, CLUSTER_FEATURES, session_df)


def risk_label(probability):
    if probability >= 0.5:
        return "Likely to purchase", "#2e7d32"
    if probability >= 0.25:
        return "Possible purchase", "#f9a825"
    return "Unlikely to purchase", "#c62828"


def confusion_plot(matrix, title):
    fig, ax = plt.subplots(figsize=(3.4, 3))
    image = ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix[i][j], ha="center", va="center",
                    color="black" if matrix[i][j] < max(max(r) for r in matrix) * 0.6 else "white")
    ax.set_xticks([0, 1], ["No", "Yes"])
    ax.set_yticks([0, 1], ["No", "Yes"])
    ax.set_xlabel("Predicted purchase")
    ax.set_ylabel("Actual purchase")
    ax.set_title(title, fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.046)
    st.pyplot(fig)
    plt.close(fig)


def ask_assistant(question, history):
    """Send a grounded question to OpenRouter. Returns (answer, error_info)."""
    if not API_KEY:
        return None, "missing_key"

    evidence = json.dumps(assistant_context, ensure_ascii=False)
    system_prompt = (
        "You are a data mining assistant for a university project. "
        "Answer ONLY from the PROJECT EVIDENCE below. Never invent statistics, "
        "model results, dataset facts or segments. If the evidence does not answer "
        "the question, say clearly that the project evidence does not contain it. "
        "Separate observed data from model predictions. A prediction does not prove "
        "causation. Be concise (max ~150 words), use plain language, and give numbers "
        "when useful.\n\nPROJECT EVIDENCE (JSON):\n" + evidence
    )

    messages = [{"role": "system", "content": system_prompt}]
    for message in history[-6:]:
        messages.append({"role": message["role"], "content": message["content"]})
    messages.append({"role": "user", "content": question})

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "X-Title": "E-Commerce Data Mining Assistant",
    }
    payload = {"model": MODEL_NAME, "messages": messages,
               "temperature": 0.2, "max_tokens": 700}

    try:
        response = requests.post(OPENROUTER_URL, headers=headers, json=payload,
                                 timeout=(10, 60))
    except requests.exceptions.Timeout:
        return None, "The request timed out. Please try again."
    except requests.exceptions.RequestException:
        return None, "Could not connect to OpenRouter. Check your connection and retry."

    if response.status_code == 401:
        return None, ("The API key was rejected (401). Check OPENROUTER_API_KEY "
                      "in your .env file or deployment settings.")
    if response.status_code == 402:
        return None, ("OpenRouter reported insufficient credits for this request (402). "
                      "Check your account balance or configure a model your account can use.")
    if response.status_code == 404 and MODEL_NAME.endswith(":batch"):
        return None, ("This batch route is unavailable through Chat Completions (404). "
                      "Set OPENROUTER_MODEL to a model that supports interactive chat.")
    if response.status_code == 429:
        return None, "OpenRouter rate limit reached (429). Wait a moment and retry."
    if response.status_code >= 400:
        return None, (f"OpenRouter returned status {response.status_code}. "
                      "Check the configured model and try again.")

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None, "OpenRouter returned an unexpected response. Please try again."
    if not isinstance(content, str) or not content.strip():
        return None, "OpenRouter returned an empty answer. Please try again."
    return content.strip(), None


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("E-Commerce Purchase Prediction & Behavior Mining")
st.caption("Data Mining - AIE323 | UCI Online Shoppers Purchasing Intention Dataset")

tabs = st.tabs([
    "Overview", "Purchase Prediction", "Visitor Segmentation", "Data Insights",
    "Model Performance", "What-If Simulator", "AI Assistant",
], key="project_tab", on_change="rerun")

# ---------------------------------------------------------------------------
# Tab 1 - Overview
# ---------------------------------------------------------------------------
with tabs[0]:
    summary = metadata["dataset_summary"]
    final = metadata["final_model"]

    st.header("Project overview")
    st.write(
        "This project predicts whether a website session will end with a purchase "
        "(`Revenue`) and groups sessions into behavioural segments. The models were "
        "trained in the project notebook and are loaded here from `models/`."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sessions (cleaned)", f"{summary['rows_after_cleaning']:,}")
    col2.metric("Purchase rate", f"{summary['purchase_rate'] * 100:.1f}%")
    col3.metric("Test sessions", f"{summary['test_rows']:,}")
    col4.metric("Best model F1", f"{final['test_metrics']['F1']:.3f}")

    st.subheader("How the data looks")
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(session_data.head(8), width="stretch", height=300)
    with right:
        st.write("**Dataset facts**")
        st.write(f"- Rows after cleaning: {summary['rows_after_cleaning']:,} "
                 f"(raw {summary['raw_rows']:,})")
        st.write(f"- Duplicate rows removed: {summary['duplicates_removed']}")
        st.write(f"- Missing values: {summary['missing_values']}")
        st.write(f"- Purchases: {summary['purchases']:,}")
        st.write(f"- Training rows: {summary['train_rows']:,} | "
                 f"Test rows: {summary['test_rows']:,} (stratified)")

    st.subheader("Objectives and findings")
    st.markdown(
        "1. Understand visitor behaviour and data quality.\n"
        "2. Predict purchases with classification models and honest metrics.\n"
        "3. Segment visitors with K-Means (without using the target).\n"
        "4. Turn the results into actionable business insights."
    )
    for insight in insights[:3]:
        st.success(f"**{insight['finding']}**  \n{insight['evidence']}")

    st.subheader("Final model")
    st.write(f"**{final['name']}** | cross-validation F1: {final['cv_f1']:.3f}")
    st.json(final["params"])
    st.caption(metadata["evaluation_note"])

# ---------------------------------------------------------------------------
# Tab 2 - Purchase prediction
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header("Purchase prediction")
    st.write("Enter a session. The saved pipeline processes it exactly as in training.")

    with st.form("prediction_form"):
        col_a, col_b, col_c = st.columns(3)

        inputs = {}
        with col_a:
            st.markdown("**Page activity**")
            inputs["Administrative"] = st.slider(
                "Administrative pages", 0, int(RANGES["Administrative"]["max"]),
                int(DEFAULTS["Administrative"]))
            inputs["Administrative_Duration"] = st.slider(
                "Administrative time (s)", 0.0, float(RANGES["Administrative_Duration"]["max"]),
                float(DEFAULTS["Administrative_Duration"]), step=10.0)
            inputs["Informational"] = st.slider(
                "Informational pages", 0, int(RANGES["Informational"]["max"]),
                int(DEFAULTS["Informational"]))
            inputs["Informational_Duration"] = st.slider(
                "Informational time (s)", 0.0, float(RANGES["Informational_Duration"]["max"]),
                float(DEFAULTS["Informational_Duration"]), step=10.0)
            inputs["ProductRelated"] = st.slider(
                "Product pages", 0, int(RANGES["ProductRelated"]["max"]),
                int(DEFAULTS["ProductRelated"]))
            inputs["ProductRelated_Duration"] = st.slider(
                "Product page time (s)", 0.0,
                float(RANGES["ProductRelated_Duration"]["max"]),
                float(DEFAULTS["ProductRelated_Duration"]), step=50.0)

        with col_b:
            st.markdown("**Quality of the visit**")
            inputs["BounceRates"] = st.slider(
                "Bounce rate", 0.0, float(RANGES["BounceRates"]["max"]),
                float(DEFAULTS["BounceRates"]), step=0.005, format="%.3f")
            inputs["ExitRates"] = st.slider(
                "Exit rate", 0.0, float(RANGES["ExitRates"]["max"]),
                float(DEFAULTS["ExitRates"]), step=0.005, format="%.3f")
            inputs["PageValues"] = st.slider(
                "PageValues", 0.0, float(RANGES["PageValues"]["max"]),
                float(DEFAULTS["PageValues"]), step=1.0)
            inputs["SpecialDay"] = st.slider(
                "SpecialDay (closeness to a special day)", 0.0, 1.0,
                float(DEFAULTS["SpecialDay"]), step=0.2)
            st.caption("Activity and PageValues limits use rounded dataset percentiles.")
            st.caption("PageValues comes from historical analytics. Verify it is available "
                       "at the intended scoring time before using these estimates live.")

        with col_c:
            st.markdown("**Session context**")
            inputs["Month"] = st.selectbox("Month", ALLOWED["Month"],
                                           index=ALLOWED["Month"].index(DEFAULTS["Month"]))
            inputs["VisitorType"] = st.selectbox(
                "Visitor type", ALLOWED["VisitorType"],
                index=ALLOWED["VisitorType"].index(DEFAULTS["VisitorType"]))
            inputs["Weekend"] = st.selectbox(
                "Day type", ALLOWED["Weekend"],
                index=ALLOWED["Weekend"].index(DEFAULTS["Weekend"]))
            for feature, label in [("OperatingSystems", "Operating system code"),
                                   ("Browser", "Browser code"), ("Region", "Region code"),
                                   ("TrafficType", "Traffic type code")]:
                options = ALLOWED[feature]
                inputs[feature] = st.selectbox(label, options, index=options.index(DEFAULTS[feature]))

        submitted = st.form_submit_button("Predict purchase probability",
                                          width="stretch")

    if submitted:
        session_df = build_session(inputs)
        probability = purchase_probability(purchase_model, session_df)
        label, color = risk_label(probability)

        st.subheader("Result")
        col1, col2, col3 = st.columns(3)
        col1.metric("Purchase probability", f"{probability * 100:.1f}%")
        col2.metric("Prediction (threshold 0.5)",
                    "Purchase" if probability >= 0.5 else "No purchase")
        col3.metric("Segment", segment_of(session_df)[1])

        st.progress(min(probability, 0.999))
        st.markdown(f"<h4 style='color:{color}'>{label}</h4>", unsafe_allow_html=True)
        st.write(
            f"The model gives this session a {probability * 100:.1f}% chance of a "
            f"purchase. This is a model estimate from past sessions, not a certainty "
            f"and not a causal claim."
        )
        if probability < 0.5:
            st.info("Tip: open the What-If tab and change the strongest features "
                    "to see how the estimate moves.")
        with st.expander("Show the session sent to the model"):
            st.dataframe(session_df.T.astype(str).rename(columns={0: "value"}),
                         width="stretch")

# ---------------------------------------------------------------------------
# Tab 3 - Segmentation
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("Visitor segmentation (K-Means)")
    clustering_info = metadata["clustering"]
    chosen_k = clustering_info["k"]
    silhouette = clustering_info["silhouette_scores"][str(chosen_k)]
    st.write(
        f"The notebook tested k = 2 to 8 and chose **k = {chosen_k}** "
        f"(silhouette {silhouette:.3f} at the selected k). "
        "`Revenue` was not used to build the segments. Purchase rates below are "
        "observed after clustering, as a description."
    )

    segments = pd.DataFrame(clustering_info["segments"])
    segments = segments.rename(columns={
        "name": "Segment", "sessions": "Sessions", "share_pct": "Share (%)",
        "purchase_rate_pct": "Purchase rate (%)", "avg_pages": "Avg pages",
        "avg_duration": "Avg duration (s)", "avg_bounce": "Avg bounce",
        "avg_exit": "Avg exit", "avg_page_values": "Avg PageValues",
    })
    st.dataframe(segments.set_index("Segment"), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Sessions per segment")
        st.bar_chart(segments.set_index("Segment")["Sessions"])
    with right:
        st.subheader("Observed purchase rate per segment")
        st.bar_chart(segments.set_index("Segment")["Purchase rate (%)"])

    st.subheader("Segment descriptions")
    overall_rate = metadata["dataset_summary"]["purchase_rate"] * 100
    for _, row in segments.iterrows():
        st.markdown(
            f"**{row['Segment']}** - {row['Sessions']:,} sessions "
            f"({row['Share (%)']:.1f}% of traffic), observed purchase rate "
            f"{row['Purchase rate (%)']:.1f}% (overall {overall_rate:.1f}%). "
            f"Average pages {row['Avg pages']:.0f}, duration "
            f"{row['Avg duration (s)']:.0f} s, PageValues "
            f"{row['Avg PageValues']:.2f}."
        )

    st.subheader("Find the segment of a session")
    with st.form("segment_form"):
        c1, c2, c3 = st.columns(3)
        seg_inputs = {}
        with c1:
            seg_inputs["Administrative"] = st.number_input(
                "Administrative pages", 0, int(RANGES["Administrative"]["max"]),
                int(DEFAULTS["Administrative"]))
            seg_inputs["Administrative_Duration"] = st.number_input(
                "Administrative time (s)", 0.0, 20000.0,
                float(DEFAULTS["Administrative_Duration"]))
            seg_inputs["Informational"] = st.number_input(
                "Informational pages", 0, int(RANGES["Informational"]["max"]),
                int(DEFAULTS["Informational"]))
        with c2:
            seg_inputs["Informational_Duration"] = st.number_input(
                "Informational time (s)", 0.0, 20000.0,
                float(DEFAULTS["Informational_Duration"]))
            seg_inputs["ProductRelated"] = st.number_input(
                "Product pages", 0, 1000, 30)
            seg_inputs["ProductRelated_Duration"] = st.number_input(
                "Product page time (s)", 0.0, 60000.0, 800.0)
        with c3:
            seg_inputs["BounceRates"] = st.number_input("Bounce rate", 0.0, 1.0, 0.02, 0.005)
            seg_inputs["ExitRates"] = st.number_input("Exit rate", 0.0, 1.0, 0.04, 0.005)
            seg_inputs["PageValues"] = st.number_input("PageValues", 0.0, 400.0, 0.0)
            seg_inputs["SpecialDay"] = st.number_input("SpecialDay", 0.0, 1.0, 0.0, 0.2)

        segment_submit = st.form_submit_button("Assign segment")

    if segment_submit:
        segment_session = build_session(seg_inputs)
        segment_id, segment_name = segment_of(segment_session)
        profile = segments.set_index("cluster").loc[segment_id]
        st.success(f"**Segment {segment_id}: {segment_name}**")
        st.write(
            f"This segment holds {int(profile['Sessions']):,} sessions with an observed "
            f"purchase rate of {profile['Purchase rate (%)']:.1f}%. It is characterised "
            f"by about {profile['Avg pages']:.0f} pages, "
            f"{profile['Avg duration (s)']:.0f} s of browsing and "
            f"PageValues {profile['Avg PageValues']:.2f} on average."
        )
        st.caption("Segments are descriptive groups of similar behaviour, not fixed "
                   "customer types.")

# ---------------------------------------------------------------------------
# Tab 4 - Data insights
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header("Data insights")
    st.write("Charts created by the notebook from the real dataset "
             "(`reports/figures/`), and the saved business insights.")

    figure_files = sorted((REPORT_DIR / "figures").glob("*.png"))
    eda_figures = [f for f in figure_files if f.name[:2] in
                   [f"{i:02d}" for i in range(1, 15)]]
    selected = st.multiselect(
        "Choose charts to show",
        options=[f.stem for f in eda_figures],
        default=[f.stem for f in eda_figures[:4]],
    )
    for stem in selected:
        path = REPORT_DIR / "figures" / f"{stem}.png"
        st.image(str(path), caption=stem.replace("_", " ").title(), width="stretch")

    st.subheader("Purchase patterns in the data")
    cleaned_sessions = session_data.drop_duplicates()
    monthly = (cleaned_sessions.groupby("Month")["Revenue"].mean() * 100).round(1)
    monthly = monthly.reindex(
        [m for m in ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
         if m in monthly.index])
    visitor = (cleaned_sessions.groupby("VisitorType")["Revenue"].mean() * 100).round(1)

    left, right = st.columns(2)
    with left:
        st.write("**Purchase rate by month (%)**")
        st.bar_chart(monthly)
    with right:
        st.write("**Purchase rate by visitor type (%)**")
        st.bar_chart(visitor)

    st.subheader("Business insights")
    for insight in insights:
        with st.expander(f"Insight {insight['id']}: {insight['finding']}"):
            st.write(f"**Evidence:** {insight['evidence']}")
            st.write(f"**Interpretation:** {insight['interpretation']}")
            st.write(f"**Suggested action:** {insight['action']}")
    st.caption("These are associations in historical data, not proof of cause and effect.")

# ---------------------------------------------------------------------------
# Tab 5 - Model performance
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Model performance")
    st.write("All metrics come from the untouched 20% test set, calculated by the notebook.")

    st.subheader("Model comparison")
    st.dataframe(model_comparison.set_index("Model").style.format("{:.4f}"),
                 width="stretch")
    st.caption("F1 measures the balance between precision and recall. PR-AUC is reported "
               "as average precision and focuses on the purchase class.")

    details = metadata["models"]
    chosen = st.selectbox("Inspect a model", list(details.keys()),
                          index=list(details.keys()).index(metadata["final_model"]["name"]))
    chosen_details = details[chosen]

    col1, col2 = st.columns([1, 1])
    with col1:
        st.write("**Metrics**")
        st.dataframe(pd.DataFrame([chosen_details["metrics"]]).set_index("Model").T,
                     width="stretch")
    with col2:
        confusion_plot(chosen_details["confusion_matrix"],
                       f"Confusion matrix - {chosen}")

    st.subheader("ROC and Precision-Recall curves")
    left, right = st.columns(2)
    with left:
        roc_df = pd.DataFrame(chosen_details["curves"]["roc"]).sort_values("fpr")
        st.write(f"**ROC curve** (AUC = {chosen_details['metrics']['ROC_AUC']:.3f})")
        st.line_chart(roc_df.set_index("fpr")["tpr"])
    with right:
        pr_df = pd.DataFrame(chosen_details["curves"]["pr"]).sort_values("recall")
        st.write(f"**PR curve** (PR-AUC = {chosen_details['metrics']['PR_AUC']:.3f})")
        st.line_chart(pr_df.set_index("recall")["precision"])

    st.subheader("Feature importance (Random Forest)")
    top_n = st.slider("Number of features to show", 5, 25, 12)
    top_importance = feature_importance.head(top_n).iloc[::-1]
    st.bar_chart(top_importance.set_index("feature")["importance"])

    st.subheader("Feature selection comparison")
    selection = pd.DataFrame(metadata["feature_selection"]["comparison"])
    st.dataframe(selection.set_index("Model").style.format("{:.4f}"),
                 width="stretch")
    st.write(f"`SelectKBest` kept {metadata['feature_selection']['k']} encoded features.")
    st.caption("The tuned full-feature forest is the deployed model.")

# ---------------------------------------------------------------------------
# Tab 6 - What-If simulator
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("What-If simulator")
    st.write(
        "Change session features and compare the model's purchase probability "
        "before and after the change."
    )

    baseline = build_session()
    base_probability = purchase_probability(purchase_model, baseline)

    def apply_preset():
        preset = st.session_state.get("wi_preset", "")
        st.session_state.wi_pages = int(DEFAULTS["ProductRelated"])
        st.session_state.wi_page_time = float(DEFAULTS["ProductRelated_Duration"])
        st.session_state.wi_pagevalues = float(DEFAULTS["PageValues"])
        st.session_state.wi_bounce = float(DEFAULTS["BounceRates"])
        st.session_state.wi_exit = float(DEFAULTS["ExitRates"])
        st.session_state.wi_visitor = DEFAULTS["VisitorType"]
        st.session_state.wi_day = DEFAULTS["Weekend"]

        if preset.startswith("Scenario 1"):
            # A deep explorer: far more product pages and much more time
            st.session_state.wi_pages = 200
            st.session_state.wi_page_time = 8000.0
        elif preset.startswith("Scenario 2"):
            # The strongest predictor moves from the median (0) to a high value
            st.session_state.wi_pagevalues = 60.0
        elif preset.startswith("Scenario 3"):
            st.session_state.wi_visitor = "New_Visitor"
            st.session_state.wi_day = "Weekend"
        elif preset.startswith("Scenario 4"):
            # Much lower exit rate: visitors leave the site less often
            st.session_state.wi_exit = 0.005
            st.session_state.wi_bounce = 0.0

    presets = [
        "Custom (keep the typical session)",
        "Scenario 1: Deep browsing (200 product pages, 8000 s)",
        "Scenario 2: Higher PageValues (0 -> 60)",
        "Scenario 3: New visitor on a weekend",
        "Scenario 4: Lower exit and bounce rates",
    ]

    if "wi_preset" not in st.session_state:
        st.session_state.wi_preset = presets[0]
    if "wi_pages" not in st.session_state:
        apply_preset()

    st.selectbox("Scenario presets", presets, key="wi_preset", on_change=apply_preset)
    st.caption("A preset fills the controls below. You can change them afterwards. "
               f"The typical session starts at {base_probability * 100:.1f}% purchase "
               "probability.")

    col1, col2 = st.columns(2)
    with col1:
        pages = st.slider("Product pages", 0, 200, key="wi_pages", step=1)
        page_time = st.slider("Product page time (s)", 0.0, 8000.0,
                              key="wi_page_time", step=50.0)
        page_values = st.slider("PageValues", 0.0, 300.0, key="wi_pagevalues", step=5.0)
    with col2:
        bounce = st.slider("Bounce rate", 0.0, 0.2, key="wi_bounce", step=0.005, format="%.3f")
        exit_rate = st.slider("Exit rate", 0.0, 0.2, key="wi_exit", step=0.005, format="%.3f")
        visitor = st.selectbox("Visitor type", ALLOWED["VisitorType"], key="wi_visitor")
        day = st.selectbox("Day type", ALLOWED["Weekend"], key="wi_day")

    modified = build_session({
        "ProductRelated": pages,
        "ProductRelated_Duration": page_time,
        "PageValues": page_values,
        "BounceRates": bounce,
        "ExitRates": exit_rate,
        "VisitorType": visitor,
        "Weekend": day,
    })
    new_probability = purchase_probability(purchase_model, modified)
    difference = new_probability - base_probability

    st.subheader("Comparison with the typical session")
    col1, col2, col3 = st.columns(3)
    col1.metric("Original probability (typical session)", f"{base_probability * 100:.1f}%")
    col2.metric("Modified probability", f"{new_probability * 100:.1f}%",
                delta=f"{difference * 100:+.1f} points")
    col3.metric("Model verdict (threshold 0.5)",
                "Purchase" if new_probability >= 0.5 else "No purchase")
    st.caption("The difference uses unrounded probabilities and is shown in percentage points.")

    chart_df = pd.DataFrame(
        {"Probability (%)": [base_probability * 100, new_probability * 100]},
        index=["Original", "Modified"])
    st.bar_chart(chart_df)

    # Show the changed features side by side. Values are formatted as text so the
    # table can hold numbers and category names in the same column.
    feature_list = ["ProductRelated", "ProductRelated_Duration", "PageValues",
                    "BounceRates", "ExitRates", "VisitorType", "Weekend",
                    "TotalPages", "TotalDuration", "AvgDurationPerPage"]
    def show_value(value):
        """Text for the table: numbers rounded, categories as they are."""
        try:
            return f"{float(value):.3f}".rstrip("0").rstrip(".")
        except (TypeError, ValueError):
            return str(value)

    changes = pd.DataFrame({
        "Feature": feature_list,
        "Original": [show_value(baseline.iloc[0][col]) for col in feature_list],
        "Modified": [show_value(modified.iloc[0][col]) for col in feature_list],
    })
    st.dataframe(changes, width="stretch", hide_index=True)

    if difference > 0.02:
        st.success("The model's estimated purchase probability increased.")
    elif difference < -0.02:
        st.warning("The model's estimated purchase probability decreased.")
    else:
        st.info("The estimate barely changed: these features do little for this session.")

    st.caption("These are model estimates under hypothetical inputs. The comparison "
               "cannot establish that changing an input causes purchases.")

# ---------------------------------------------------------------------------
# Tab 7 - AI assistant
# ---------------------------------------------------------------------------
with tabs[6]:
    st.header("AI Data Mining Assistant")
    st.write(
        "Ask about the dataset, the models, the segments or the business insights. "
        "The assistant uses the saved project evidence "
        "(`reports/assistant_context.json`)."
    )

    if not API_KEY:
        st.warning(
            "No OpenRouter API key found. The assistant is disabled, but every other "
            "tab still works.\n\n"
            "1. Copy `.env.example` to `.env` in the project folder.\n"
            "2. Set `OPENROUTER_API_KEY=sk-or-...` from https://openrouter.ai/keys\n"
            "3. Optionally set `OPENROUTER_MODEL` (default: "
            f"`{DEFAULT_MODEL}`).\n"
            "4. Restart the app."
        )

    st.caption(f"Model: `{MODEL_NAME}` | "
               f"context size: {len(json.dumps(assistant_context)) / 1024:.1f} KB")

    example_questions = [
        "Which features are most important for predicting purchases?",
        "Which visitor segment has the highest observed purchase rate?",
        "How does the best classification model perform on the test set?",
    ]
    st.write("**Example questions**")
    example_cols = st.columns(3)
    for column, question in zip(example_cols, example_questions):
        if column.button(question, width="stretch", key=question):
            st.session_state.pending_question = question

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about the project...")
    if "pending_question" in st.session_state and st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    if question:
        if not API_KEY:
            st.error("Add OPENROUTER_API_KEY to your .env file first (see above).")
        else:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking with the project evidence..."):
                    answer, error = ask_assistant(question, st.session_state.chat_history)
                if answer:
                    st.markdown(answer)
                    st.session_state.chat_history.extend([
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ])
                else:
                    message_text = {
                        "missing_key": "Add OPENROUTER_API_KEY to your .env file.",
                    }.get(error, error)
                    st.error(message_text)

    if st.session_state.chat_history:
        st.button("Clear chat", on_click=lambda: st.session_state.chat_history.clear())

    with st.expander("What evidence does the assistant receive?"):
        st.write("A compact JSON summary of the dataset, model metrics, feature "
                 "importance, segments, insights and limitations. The full dataset "
                 "is never sent.")
        st.json({
            "dataset": assistant_context["dataset"],
            "final_model_metrics": assistant_context["final_model"]["test_metrics"],
            "top_features": assistant_context["top_features"][:3],
        })

st.sidebar.header("About")
st.sidebar.write("**Data Mining - AIE323**  \n"
                 "E-Commerce Purchase Prediction & Behavior Mining")
st.sidebar.write(f"Model: `{metadata['final_model']['name']}`")
st.sidebar.write(f"Segments: K-Means with k = {metadata['clustering']['k']}")
st.sidebar.info("Run `streamlit run app/app.py` from the project folder. "
                "The notebook must be executed first to create the model files.")
