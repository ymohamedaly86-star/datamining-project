"""Create the demo documents from the real project results.

Outputs:
  docs/AI_ASSISTANT_DEMO.md   - three demo questions with local answer references
  docs/WHAT_IF_SCENARIOS.md   - four What-If scenarios with real model output
  reports/demo_script.md     - 3-5 minute presentation script

Every number comes from models/model_metadata.json, reports/*.json and the
trained models loaded here. Run after the notebook:
    python tools/make_docs.py
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
DOCS_DIR.mkdir(exist_ok=True)
REPORTS_DIR = BASE_DIR / "reports"

sys.path.insert(0, str(BASE_DIR / "app"))
from model_utils import make_session, purchase_probability, cluster_segment  # noqa: E402

metadata = json.loads((BASE_DIR / "models" / "model_metadata.json").read_text(encoding="utf-8"))
context = json.loads((BASE_DIR / "reports" / "assistant_context.json").read_text(encoding="utf-8"))
model = joblib.load(BASE_DIR / "models" / "best_purchase_model.joblib")
cluster_model = joblib.load(BASE_DIR / "models" / "clustering_model.joblib")

NUMERIC = metadata["features"]["numeric"]
CATEGORICAL = metadata["features"]["categorical"]
DEFAULTS = metadata["input_defaults"]

final = metadata["final_model"]
metrics = final["test_metrics"]
cm = metadata["models"][final["name"]]["confusion_matrix"]
top_features = metadata["feature_importance"][:5]
segments = sorted(metadata["clustering"]["segments"], key=lambda s: s["purchase_rate_pct"], reverse=True)


def build(overrides=None):
    return make_session(DEFAULTS, NUMERIC, CATEGORICAL, overrides)


def prob(session_df):
    return purchase_probability(model, session_df) * 100


# ---------------------------------------------------------------------------
# 1. AI assistant demo (verified reference answers, built from the evidence)
# ---------------------------------------------------------------------------
best_segment = segments[0]
lowest_segment = segments[-1]
overall = metadata["dataset_summary"]["purchase_rate"] * 100

feature_lines = "\n".join(
    f"| {i + 1} | {row['feature']} | {row['importance']:.3f} |"
    for i, row in enumerate(top_features))

qa = f"""# AI Assistant Demo Questions and Answer Key

The answer key below comes from `reports/assistant_context.json`,
`models/model_metadata.json`, and the executed notebook. The three questions
were checked against local evidence and used in request tests. Live answers
require an OpenRouter key and an available model.

---

## Question 1: Which features are most important for predicting purchases?

**Reference answer (from `models/model_metadata.json`):**

The strongest feature is **{top_features[0]['feature']}** with a Random Forest
importance of **{top_features[0]['importance']:.3f}**, far above the next one
({top_features[1]['feature']}, {top_features[1]['importance']:.3f}). Permutation
importance on the test set agrees: shuffling PageValues drops F1 by
{context['permutation_importance_top'][0]['f1_drop']:.2f}.

Top five features:

| Rank | Feature | Importance |
|---|---|---|
{feature_lines}

PageValues is a transaction-derived page-value statistic. Feature importance
describes the fitted model's reliance on an input. Prospective use requires
checking that the statistic is available before the prediction time.

---

## Question 2: Which visitor segment has the highest observed purchase rate?

**Reference answer (from the clustering results):**

The segment **"{best_segment['name']}"** has the highest observed purchase rate:
**{best_segment['purchase_rate_pct']:.1f}%** on {best_segment['sessions']:,} sessions
({best_segment['share_pct']:.1f}% of all sessions), far above the overall
{overall:.1f}%. Its sessions average {best_segment['avg_pages']:.0f} pages and
{best_segment['avg_duration']:.0f} seconds of browsing.

For contrast, the lowest segment, "{lowest_segment['name']}", converts at
{lowest_segment['purchase_rate_pct']:.1f}%.

The cluster pipeline uses behavioral inputs. The purchase rate describes the
sessions in each fitted segment after assignment.

---

## Question 3: How does the best classification model perform on the test set?

**Reference answer for {metadata['dataset_summary']['test_rows']:,} holdout sessions**

The deployed model is the **{final['name']}**. On the untouched test set:

| Metric | Value |
|---|---|
| Accuracy | {metrics['Accuracy']:.4f} |
| Precision | {metrics['Precision']:.4f} |
| Recall | {metrics['Recall']:.4f} |
| F1 | {metrics['F1']:.4f} |
| ROC-AUC | {metrics['ROC_AUC']:.4f} |
| PR-AUC | {metrics['PR_AUC']:.4f} |

The confusion matrix contains {cm[0][0]:,} true negatives, {cm[0][1]:,} false
positives, {cm[1][0]:,} false negatives and {cm[1][1]:,} true positives.

About {metrics['Accuracy'] * 100:.1f}% accuracy looks high, but a model that
always says "no purchase" already gets {metadata['models']['Dummy (most frequent)']['metrics']['Accuracy'] * 100:.1f}%.
The real gains are in recall ({metrics['Recall']:.2f}) and PR-AUC
({metrics['PR_AUC']:.3f}, against a {metadata['dataset_summary']['test_purchase_rate']:.3f}
chance level).

---

## How to reproduce the demo

1. Set `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` in `.env` using the README.
2. Start the app with `python -m streamlit run app/app.py` and open **AI Assistant**.
3. Click each suggested question or paste it into the chat box.
4. Compare the answer with the figures above. If a number differs, check it
   against the displayed project evidence before using it in the presentation.

Generated text can misquote evidence. If artifacts are refreshed by running
the notebook, rebuild this answer key with `python tools/make_docs.py`.
"""

# ---------------------------------------------------------------------------
# 2. What-If scenarios (real model runs)
# ---------------------------------------------------------------------------
baseline = build()
base_prob = prob(baseline)
base_segment = cluster_segment(cluster_model, metadata, NUMERIC, baseline)[1]

scenarios = [
    {
        "title": "Scenario 1 - Deep browsing (200 product pages, 8000 s)",
        "changes": {"ProductRelated": 200, "ProductRelated_Duration": 8000.0},
        "why": "A visitor looks at far more products and stays much longer on product pages.",
    },
    {
        "title": "Scenario 2 - Higher PageValues (0 -> 60)",
        "changes": {"PageValues": 60.0},
        "why": "This tests the fitted model's sensitivity to its strongest reported feature.",
    },
    {
        "title": "Scenario 3 - New visitor on a weekend",
        "changes": {"VisitorType": "New_Visitor", "Weekend": "Weekend"},
        "why": "This gives the same browsing activity a different visitor type and day context.",
    },
    {
        "title": "Scenario 4 - Lower exit and bounce rates",
        "changes": {"BounceRates": 0.0, "ExitRates": 0.005},
        "why": "This tests the model's response to two lower early-exit signals.",
    },
]

scenario_blocks = []
scenario_rows = []
scenario_results = []
for scenario in scenarios:
    modified = build(scenario["changes"])
    new_prob = prob(modified)
    delta = new_prob - base_prob
    new_segment = cluster_segment(cluster_model, metadata, NUMERIC, modified)[1]
    scenario_results.append(new_prob)
    scenario_blocks.append(f"""## {scenario['title']}

{scenario['why']}

| Feature | Original | Modified |
|---|---|---|
| ProductRelated | {baseline.iloc[0]['ProductRelated']:.0f} | {modified.iloc[0]['ProductRelated']:.0f} |
| ProductRelated_Duration (s) | {baseline.iloc[0]['ProductRelated_Duration']:.0f} | {modified.iloc[0]['ProductRelated_Duration']:.0f} |
| PageValues | {baseline.iloc[0]['PageValues']:.1f} | {modified.iloc[0]['PageValues']:.1f} |
| BounceRates | {baseline.iloc[0]['BounceRates']:.3f} | {modified.iloc[0]['BounceRates']:.3f} |
| ExitRates | {baseline.iloc[0]['ExitRates']:.3f} | {modified.iloc[0]['ExitRates']:.3f} |
| VisitorType | {baseline.iloc[0]['VisitorType']} | {modified.iloc[0]['VisitorType']} |
| Weekend | {baseline.iloc[0]['Weekend']} | {modified.iloc[0]['Weekend']} |
| TotalPages (derived) | {baseline.iloc[0]['TotalPages']:.0f} | {modified.iloc[0]['TotalPages']:.0f} |

The modeled probability changes from **{base_prob:.1f}%** to
**{new_prob:.1f}%** (**{delta:+.1f} percentage points**).
The original segment is {base_segment} and the modified segment is {new_segment}.
""")
    scenario_rows.append(f"| {scenario['title']} | {base_prob:.1f}% | {new_prob:.1f}% | {delta:+.1f} pp |")

what_if = f"""# What-If Scenarios (real model output)

These scenarios were produced by running the **saved** model
(`models/best_purchase_model.joblib`) on a baseline session and then on modified
sessions. The same numbers appear in the **What-If Simulator** tab when the
matching preset is selected.

The app's **baseline session** uses rounded training medians and most frequent
categories. Its purchase probability is **{base_prob:.1f}%** and its segment
is **{base_segment}**. Differences use unrounded model estimates.

| Scenario | Original | Modified | Difference |
|---|---|---|---|
{chr(10).join(scenario_rows)}

{chr(10).join(scenario_blocks)}

---

## How to reproduce

1. Start the app with `python -m streamlit run app/app.py`.
2. Open **What-If Simulator**.
3. Choose a preset (the sliders fill in) and read the two probabilities.

## Important interpretation note

Model predictions do not establish causation. An intervention would need a
controlled test to measure its effect in the store. PageValues is a
transaction-derived model input, so its scenario is a sensitivity check.
"""

# ---------------------------------------------------------------------------
# 3. Demo script
# ---------------------------------------------------------------------------
demo_script = f"""# 3–5 Minute Demonstration Script

## Before class

From the extracted project root, start the app. Open the executed notebook at
its model comparison table and keep the AI answer key handy.

```text
python -m streamlit run app/app.py
```

If you have an OpenRouter key, configure `.env` and rehearse the three questions
before class. During the demo, switch to the [local answer key](../docs/AI_ASSISTANT_DEMO.md)
if the service is unavailable or slow. Identify those figures as reference answers.

## 0:00–0:35 | Problem and data

Open **Overview**.

> We studied {metadata['dataset_summary']['rows_after_cleaning']:,} cleaned shopping sessions from the UCI dataset. We want to estimate whether a session ends in a purchase and discover groups with similar browsing behavior. The original file has 17 predictors and a purchase label. About {overall:.1f}% of the cleaned sessions resulted in a purchase.

## 0:35–1:10 | Findings and model

Open **Data Insights**, then **Model Performance**. Point to the PageValues chart
and the holdout F1 and PR-AUC.

> Buyers tend to have higher PageValues. The majority-class baseline gets {metadata['models']['Dummy (most frequent)']['metrics']['Accuracy'] * 100:.1f}% accuracy by predicting no purchases, so we track buyer recall and precision. We compared Logistic Regression, a Decision Tree and a Random Forest. We used training-only cross-validation and evaluated the tuned Random Forest on a separate test set. Its test F1 is {metrics['F1']:.3f} and its average precision is {metrics['PR_AUC']:.3f}.

## 1:10–1:45 | Purchase prediction

Open **Purchase Prediction**. Leave the example values in place and click the
prediction button. Point to the probability and resulting purchase classification.

> The form builds the derived session fields and passes them through the saved preprocessing and model. The default session scores {base_prob:.1f}%.

## 1:45–2:15 | Visitor segmentation

In **Visitor Segmentation**, click **Assign segment** with the default values.
Point out the returned segment and compare the observed conversion rates.

> K-Means groups similar sessions using scaled browsing features. For this run we use {metadata['clustering']['k']} clusters. The highest observed purchase rate is {best_segment['purchase_rate_pct']:.1f}% for {best_segment['name']}. We calculated purchase rates after assigning the clusters.

## 2:15–3:20 | AI Assistant

Open **AI Assistant** and click the three suggested questions in turn. Allow
about 15 seconds per question. Use the answer key if needed.

1. **Which features are most important for predicting purchases?** Look for {top_features[0]['feature']} and its forest importance of {top_features[0]['importance']:.3f}.
2. **Which visitor segment has the highest observed purchase rate?** Look for {best_segment['name']} at {best_segment['purchase_rate_pct']:.1f}%.
3. **How does the best classification model perform on the test set?** Check its F1 of {metrics['F1']:.4f} and average precision of {metrics['PR_AUC']:.4f}.

> The assistant sends an aggregate evidence file with our question. The metrics on screen can be checked against the notebook.

## 3:20–4:20 | Three What-If scenarios

Open **What-If Simulator**. Select each preset and point to the original bar,
modified bar and percentage-point change.

1. **Deep browsing** changes product pages to 200 and product-page time to 8,000 seconds. The estimate moves from {base_prob:.1f}% to {scenario_results[0]:.1f}%.
2. **Higher PageValues** sets PageValues to 60. The estimate moves from {base_prob:.1f}% to {scenario_results[1]:.1f}%.
3. **New visitor on a weekend** changes the visitor category and day type. The estimate moves from {base_prob:.1f}% to {scenario_results[2]:.1f}%.

> Each pair comes from the same trained model. These predictions do not establish causation.

## 4:20–4:45 | Limitations and next step

> Our results come from one site's historical sessions. Some inputs may be available only late in a session. We'd test a model using only early, pre-purchase signals, and compare calibration and average precision on a later cohort.

## Potential instructor questions

- **Why these algorithms?** The dummy model shows what majority guessing achieves. Logistic Regression, a Decision Tree and a Random Forest let us compare linear, nonlinear and ensemble approaches.
- **Why Logistic Regression?** It is a useful linear reference with interpretable coefficients and a compact fit on scaled and encoded inputs.
- **Why Random Forest?** Averaging many trees can model nonlinear feature interactions and reduce the instability of a single tree. We tune using training-fold F1.
- **What is class imbalance?** The purchase class accounts for only {overall:.1f}% of cleaned sessions. A model can get high accuracy by missing almost all buyers.
- **Why ROC-AUC and PR-AUC?** ROC-AUC measures ranking across positive and negative cases. PR-AUC, reported as average precision, summarizes the precision and recall tradeoff for the rarer buyer class.
- **What is data leakage?** Leakage occurs when training uses information unavailable at prediction time or information from held-out examples. We split before learned preprocessing, use training-only cross-validation, and document the timing caveat for PageValues.
- **Why K-Means?** Its centers give reproducible profiles for continuous browsing data. Scaling keeps duration units from dominating the distance calculation.
- **How were clusters selected?** We evaluated standardized features for k from 2 through 8 with inertia and silhouette, chose k = {metadata['clustering']['k']}, and named segments by their measured behavior. `Revenue` is used afterward to describe conversion.
- **What does feature importance mean?** It describes influence on the fitted model. The forest's split-based ranking is cross-checked by measuring the change in F1 when an input is shuffled.
- **How does the AI assistant access evidence?** The app includes the notebook's aggregate JSON in the OpenRouter request, with instructions to use those facts and report gaps. Compare figures with the local answer key.
- **How does the What-If tool work?** It applies changed controls to a copy of the baseline, recalculates the derived inputs for both sessions, then runs the same saved pipeline on each. The chart shows probability and the percentage-point difference.
- **What are the limitations?** One historical site limits generalization. Feature timing constrains early predictions, the scores have not been calibrated, and cluster conversion rates are descriptive. We would validate on a later cohort and test any intervention experimentally.
"""

(DOCS_DIR / "AI_ASSISTANT_DEMO.md").write_text(qa, encoding="utf-8")
(DOCS_DIR / "WHAT_IF_SCENARIOS.md").write_text(what_if, encoding="utf-8")
(REPORTS_DIR / "demo_script.md").write_text(demo_script, encoding="utf-8")
(DOCS_DIR / "DEMO_SCRIPT.md").write_text(
    "# Demonstration Script\n\n[Open the presentation script](../reports/demo_script.md).\n",
    encoding="utf-8",
)

print("Demo documentation written to", DOCS_DIR, "and", REPORTS_DIR)
print("Baseline probability: {:.1f}%".format(base_prob))
for scenario in scenarios:
    print(scenario["title"], "->", "{:.1f}%".format(prob(build(scenario["changes"]))))
