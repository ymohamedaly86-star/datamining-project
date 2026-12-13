"""Build reports/final_project_report.pdf from the notebook exports.

Run after the notebook and tools/make_docs.py. Requires Chrome, Chromium or
Microsoft Edge. Set REPORT_BROWSER to the browser executable to override lookup.
"""

import json
import os
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"
FIG_DIR = REPORT_DIR / "figures"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text(value):
    return escape(str(value))


def table(headers, rows, css_class=""):
    head = "".join(f"<th scope='col'>{text(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{text(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<table class='{css_class}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def figure(filename, caption):
    path = FIG_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Notebook figure is missing: {path}")
    return (
        f"<figure><img src='{path.as_uri()}' alt='{text(caption)}'>"
        f"<figcaption>{text(caption)}</figcaption></figure>"
    )


def what_if_rows():
    path = BASE_DIR / "docs" / "WHAT_IF_SCENARIOS.md"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("| Scenario "):
            cells = [value.strip() for value in line.strip().strip("|").split("|")]
            _, separator, scenario = cells[0].partition(" - ")
            if len(cells) == 4 and separator:
                cells[0] = scenario
                rows.append(cells)
    if len(rows) < 3:
        raise ValueError("Run tools/make_docs.py to generate at least three scenario results.")
    return rows


STYLES = """
@page {
  size: A4;
  margin: 18mm 16mm 16mm;
  @top-left {
    content: "AIE323  /  DATA MINING";
    font: 8pt "Segoe UI", Arial, sans-serif;
    color: #425b6a;
  }
  @top-right {
    content: "E-COMMERCE PURCHASE PREDICTION";
    font: 8pt "Segoe UI", Arial, sans-serif;
    color: #425b6a;
  }
  @bottom-right {
    content: counter(page) " / " counter(pages);
    font: 8.5pt "Segoe UI", Arial, sans-serif;
    color: #425b6a;
  }
}
@page cover {
  @top-left { content: none; }
  @top-right { content: none; }
  @bottom-right { content: none; }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font: 11pt/1.42 "Segoe UI", Arial, sans-serif;
  color: #192d3a;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
article {
  border-top: 3px solid #13675f;
  padding-top: 9mm;
  break-after: page;
}
article:last-child { break-after: auto; }
article.cover {
  page: cover;
  padding-top: 13mm;
}
h1, h2, h3, p, ul, ol { margin: 0; }
h1 { font-size: 39pt; letter-spacing: -0.055em; line-height: 1.08; }
h2 {
  font-size: 19pt;
  color: #16374a;
  line-height: 1.16;
  margin: 17px 0 8px;
  break-after: avoid;
}
h3 { font-size: 12pt; margin: 10px 0 4px; line-height: 1.25; break-after: avoid; }
p { margin: 6px 0 9px; }
ul, ol { padding-left: 20px; margin: 6px 0 10px; }
li { margin-bottom: 5px; }
a { color: #105d56; text-decoration: none; border-bottom: 1px solid #83aaa5; }
code { font-family: Consolas, monospace; font-size: 0.9em; color: #18475c; }
.kicker {
  text-transform: uppercase;
  letter-spacing: .15em;
  color: #13675f;
  font-size: 9pt;
  font-weight: 700;
}
.cover h1 { max-width: 165mm; margin: 21mm 0 10mm; }
.cover .lead { max-width: 144mm; font-size: 15pt; color: #425b6a; line-height: 1.4; }
.cover .source { margin-top: 16mm; color: #425b6a; font-size: 10pt; }
.scoreboard { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 21mm 0 0; }
.scoreboard div { padding: 12px 13px 15px; border-top: 2px solid #13675f; background: #eff6f3; }
.scoreboard strong { display: block; font-size: 23pt; color: #16374a; font-weight: 650; }
.scoreboard span { font-size: 9.5pt; }
table { border-collapse: collapse; width: 100%; margin: 9px 0 12px; font: 9.6pt/1.3 "Segoe UI", Arial, sans-serif; }
th, td { padding: 6px 7px; border-bottom: 1px solid #d7e5e8; text-align: left; }
th { background: #e5f1ee; color: #16374a; font-weight: 700; }
tbody tr:nth-child(even) { background: #f4f8f8; }
tr { break-inside: avoid; }
.numbers td:not(:first-child), .numbers th:not(:first-child) { text-align: right; font-variant-numeric: tabular-nums; }
.models td:not(:first-child) { white-space: nowrap; }
.models tbody tr:last-child { font-weight: 700; }
.segments th, .segments td { padding-left: 6px; padding-right: 6px; }
.summary td:first-child { width: 25%; font-weight: 600; }
figure { margin: 10px 0 12px; text-align: center; break-inside: avoid; min-width: 0; }
figure img { display: block; width: 100%; height: auto; object-fit: contain; }
figcaption { font-size: 9pt; color: #425b6a; margin-top: 4px; line-height: 1.28; }
.figures { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; align-items: start; }
.figures figure img { height: 194px; }
.figures.tall figure img { height: 218px; }
.solo figure img { max-height: 285px; }
.solo.heatmap figure img { max-height: 310px; }
.solo.cluster-plots figure img { max-height: 188px; }
.callout { background: #eef6f3; border-left: 3px solid #13675f; padding: 9px 12px; margin-top: 10px; }
.callout p { margin: 0; }
.insights { margin-top: 10px; }
.insight { border-top: 1px solid #d7e5e8; padding-top: 7px; margin-bottom: 11px; break-inside: avoid; }
.insight h3 { margin-top: 0; }
.insight p { margin: 3px 0; font-size: 10.7pt; }
.refs { font-size: 9.5pt; }
"""


def build_html():
    metadata = read_json(BASE_DIR / "models" / "model_metadata.json")
    insights = read_json(REPORT_DIR / "project_insights.json")
    context = read_json(REPORT_DIR / "assistant_context.json")
    summary = metadata["dataset_summary"]
    final = metadata["final_model"]
    metrics = final["test_metrics"]
    models = metadata["models"]
    clustering = metadata["clustering"]
    segments = sorted(clustering["segments"], key=lambda item: item["purchase_rate_pct"], reverse=True)
    selection = metadata["feature_selection"]
    eda = context["eda_findings"]
    weekend = eda["purchase_rate_weekend_pct"]
    monthly = eda["purchase_rate_by_month_pct"]
    visitors = eda["purchase_rate_by_visitor_type_pct"]
    pages = eda["mean_pages_by_outcome"]
    behaviors = eda["mean_session_values_by_outcome"]
    cluster_k = clustering["k"]
    cluster_silhouette = clustering["silhouette_scores"][str(cluster_k)]
    best_k = max(clustering["silhouette_scores"], key=clustering["silhouette_scores"].get)
    best_silhouette = clustering["silhouette_scores"][best_k]
    model_metrics = ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC")
    metric_labels = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC")
    baseline = models["Dummy (most frequent)"]["metrics"]
    confusion = models[final["name"]]["confusion_matrix"]
    test_purchases = sum(confusion[1])
    params = final["params"]
    leading_feature = metadata["feature_importance"][0]
    leading_permutation = context["permutation_importance_top"][0]
    selection_cv = selection.get("cv_f1")
    selection_note = ""
    if selection_cv:
        selection_note = (
            f"<p>Mean training-only CV F1 was {selection_cv['full']:.4f} with all features "
            f"and {selection_cv['selected']:.4f} after feature selection. "
            "The full-feature forest supplies the application. The reduced pipeline measures the trade-off with fewer features.</p>"
        )
    diagnostic = metadata.get("page_values_diagnostic")
    diagnostic_note = ""
    if diagnostic:
        diagnostic_note = (
            "<p>With the same forest parameters and PageValues excluded, F1 was "
            f"{diagnostic['F1']:.4f}, ROC-AUC was {diagnostic['ROC_AUC']:.4f} and average precision "
            f"was {diagnostic['PR_AUC']:.4f} on the same holdout. The diagnostic keeps the other "
            "recorded-session features and isolates sensitivity to removing PageValues.</p>"
        )
    model_table = table(
        ("Model", *metric_labels),
        ((name, *(f"{result['metrics'][metric]:.4f}" for metric in model_metrics))
         for name, result in models.items()),
        "models numbers",
    )
    selection_table = table(
        ("Feature set", *metric_labels),
        ((row["Model"], *(f"{row[metric]:.4f}" for metric in model_metrics))
         for row in selection["comparison"]),
        "numbers",
    )
    segment_table = table(
        ("Segment", "Sessions", "Share", "Pages", "Duration (s)", "Bounce rate", "Purchase rate"),
        ((segment["name"], f"{segment['sessions']:,}", f"{segment['share_pct']:.1f}%",
          f"{segment['avg_pages']:.1f}", f"{segment['avg_duration']:,.0f}",
          f"{segment['avg_bounce']:.3f}", f"{segment['purchase_rate_pct']:.1f}%")
         for segment in segments),
        "segments numbers",
    )
    insight_html = "".join(
        f'<div class="insight"><h3>{item["id"]}. {text(item["finding"])}</h3>'
        f"<p>{text(item['evidence'])}</p><p><strong>Action.</strong> {text(item['action'])}</p></div>"
        for item in insights
    )
    eda_early = table(
        ("Notebook figure", "Interpretation"),
        [
            ("01 · Revenue distribution", f"{summary['purchase_rate']:.2%} of cleaned sessions end in a purchase."),
            ("02 · Month", f"November has the highest observed rate ({monthly['Nov']:.1f}%). February has the lowest ({monthly['Feb']:.1f}%)."),
            ("03 · Visitor type", f"New visitors convert at {visitors['New_Visitor']:.1f}% and returning visitors at {visitors['Returning_Visitor']:.1f}%."),
            ("04 · Weekend", f"Weekend conversion is {weekend['Weekend']:.1f}% and weekday conversion is {weekend['Weekday']:.1f}%."),
            ("05 · PageValues", f"Mean PageValues is {behaviors['True']['PageValues']:.2f} for buyers and {behaviors['False']['PageValues']:.2f} for non-buyers."),
            ("06 · BounceRates", "Bounce rates concentrate near zero with a long right tail."),
            ("07 · ExitRates", "Exit rates also skew right. They summarize exits from viewed pages."),
        ],
        "summary",
    )
    eda_late = table(
        ("Notebook figure", "Interpretation"),
        [
            ("08 · Depth and time", "Sessions that view more product pages tend to spend more time on them. Both outcomes appear throughout the plot."),
            ("09 · Correlations", "Page counts and durations overlap strongly, as do bounce and exit rates."),
            ("10 · Traffic type", "Purchase rates vary among the ten most common traffic codes. Consider counts when comparing sources."),
            ("11 · Session time", f"Buyers average {behaviors['True']['TotalDuration_seconds']:,.0f} seconds on pages. Non-buyers average {behaviors['False']['TotalDuration_seconds']:,.0f} seconds."),
            ("12 · Visitor type and month", "Purchase rates by visitor type vary across months. Small cells are unstable."),
            ("13 · Pages by outcome", f"Buyers average {pages['True']['ProductRelated']:.1f} product pages. Non-buyers average {pages['False']['ProductRelated']:.1f}."),
            ("14 · Outlier analysis", "Product-page time has a long upper tail. The project kept the flagged sessions."),
        ],
        "summary",
    )
    scenarios = table(
        ("Scenario preset", "Original", "Modified", "Difference"),
        what_if_rows(),
        "numbers",
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>E-Commerce Purchase Prediction &amp; Behavior Mining | AIE323</title>
<style>{STYLES}</style></head><body>

<article class="cover">
<p class="kicker">AIE323 &nbsp; / &nbsp; Data Mining &nbsp; / &nbsp; Final project report</p>
<h1>E-Commerce Purchase Prediction &amp; Behavior Mining</h1>
<p class="lead">Predicting purchases from browsing sessions, grouping visitor behavior, and exploring both results in Streamlit.</p>
<div class="scoreboard">
  <div><strong>{summary['rows_after_cleaning']:,}</strong><span>Cleaned sessions</span></div>
  <div><strong>{metrics['F1']:.3f}</strong><span>Held-out purchase F1</span></div>
  <div><strong>{cluster_k}</strong><span>Behavioral segments</span></div>
</div>
<p class="source"><strong>Study data</strong><br>UCI Online Shoppers Purchasing Intention Dataset</p>
</article>

<article>
<p class="kicker">Project scope and data</p>
<h2>1. Introduction</h2>
<p>Online shops can use session-level browsing data to understand engagement and review which sessions are associated with purchases. This project combines purchase classification with behavioral segmentation and packages the fitted pipelines in a Streamlit application.</p>

<h2>2. Problem definition and objectives</h2>
<p>Given a session's recorded attributes, estimate whether it ends in a purchase. The project compares a majority-class baseline and three classifiers, explains model behavior, profiles similar sessions and develops business actions that a shop could evaluate.</p>

<h2>3. Dataset description</h2>
<p>The UCI dataset contains {summary['raw_rows']:,} session records with {summary['columns'] - 1} predictors and the Boolean target <code>Revenue</code> [1, 2]. Ten predictors are numerical. The other seven describe month, visitor category, weekend status, and codes for operating system, browser, region and traffic type.</p>
{table(("Cleaned sample", "Missing cells", "Observed purchases", "Train / test"),
        [(f"{summary['rows_after_cleaning']:,} sessions", summary["missing_values"],
          f"{summary['purchases']:,} ({summary['purchase_rate']:.2%})",
          f"{summary['train_rows']:,} / {summary['test_rows']:,}")])}

<h2>4. Data preparation</h2>
<p>We removed {summary['duplicates_removed']:,} exact feature-and-label duplicates before stratification. The IQR rule flagged unusually high durations and PageValues. Flagged observations were retained because long browsing and high page values are meaningful patterns in this dataset.</p>
<p>The 80/20 split is stratified by <code>Revenue</code>. Numeric predictors use median imputation and standard scaling. Categorical predictors use most-frequent imputation and one-hot encoding that tolerates unknown categories. Each cross-validation fold fits these steps, plus any supervised feature selection, only on its training part [3].</p>

<h2>5. Feature engineering</h2>
{table(("Engineered predictor", "Row-level calculation"), [
        ("TotalPages", "Sum of administrative, informational and product-related page counts."),
        ("TotalDuration", "Sum of time in the three page categories, measured in seconds."),
        ("AvgDurationPerPage", "TotalDuration divided by TotalPages. Uses zero when the page count is zero."),
        ], "summary")}
<p>The notebook and app use the same definitions. These calculations use fields from the individual session.</p>
</article>

<article>
<p class="kicker">Exploratory data analysis / 1 of 2</p>
<h2>6. Exploratory data analysis</h2>
<p>The notebook includes fourteen visualizations with interpretations. The plots in this section show the original sample before duplicate removal. Numeric summaries in the tables use the cleaned sample. Group sizes differ, so rates should be read alongside their counts.</p>
<div class="figures">
{figure("01_revenue_distribution.png", "Figure 1. Purchases form the minority class.")}
{figure("02_purchase_rate_by_month.png", "Figure 2. Observed purchase rates vary by month.")}
{figure("03_purchase_rate_by_visitor_type.png", "Figure 3. New visitors had the highest observed rate.")}
{figure("05_pagevalues_distribution.png", "Figure 5. PageValues distributions differ by outcome.")}
</div>
{eda_early}
</article>

<article>
<p class="kicker">Exploratory data analysis / 2 of 2</p>
<h2>Browsing depth, traffic and outliers</h2>
<div class="solo heatmap">
{figure("09_correlation_heatmap.png", "Figure 9. Numeric correlations show overlap among some browsing measures.")}
</div>
<div class="figures">
{figure("08_product_pages_vs_duration.png", "Figure 8. Product-page count and time are positively related.")}
{figure("12_visitor_type_month_heatmap.png", "Figure 12. Visitor groups show different monthly patterns.")}
</div>
{eda_late}
</article>

<article>
<p class="kicker">Supervised learning</p>
<h2>7. Classification algorithms</h2>
<p>The dummy classifier predicts the majority class. Logistic Regression provides a linear comparison. A Decision Tree can capture non-linear rules and interactions. Random Forest averages many trees to improve stability. Each fitted classifier except the dummy uses balanced class weights.</p>

<h2>8. Model evaluation and comparison</h2>
{model_table}
<p>The held-out set has {summary['test_rows']:,} sessions and {test_purchases:,} purchases. The dummy reaches {baseline['Accuracy']:.1%} accuracy and finds zero buyers. PR-AUC is average precision [4] and the baseline is {baseline['PR_AUC']:.4f}. ROC-AUC measures ranking across thresholds, while F1 summarizes precision and recall at the classifier's operating point.</p>
<p>The fitted {text(final['name'])} correctly flags {confusion[1][1]:,} purchases, misses {confusion[1][0]:,} and incorrectly flags {confusion[0][1]:,} non-purchases. Threshold choice depends on the cost of contacting the latter and the value of finding additional buyers.</p>
<div class="figures tall">
{figure("16_roc_curves.png", "Figure 16. Held-out receiver operating characteristic curves.")}
{figure("17_precision_recall_curves.png", "Figure 17. Held-out precision-recall curves.")}
</div>

<h2>9. Hyperparameter tuning</h2>
<p>Random Forest was the planned tuning experiment. GridSearchCV used three stratified folds within training and maximized mean purchase-class F1. Its best mean CV F1 was {final['cv_f1']:.4f}. The selected parameters were {params['model__n_estimators']} trees, {'no fixed depth limit' if params['model__max_depth'] is None else f"maximum depth {params['model__max_depth']}"} and at least {params['model__min_samples_leaf']} samples per leaf.</p>
</article>

<article>
<p class="kicker">Model interpretation</p>
<h2>10. Feature importance and feature selection</h2>
<p>Random Forest impurity importance ranks the transformed features. The largest weight is {leading_feature['importance']:.3f} for <code>{text(leading_feature['feature'])}</code>. The strongest held-out permutation result is <code>{text(leading_permutation['feature'])}</code>, with an average F1 decrease of {leading_permutation['f1_drop']:.3f} after shuffling. These are measures of model reliance. Correlated features can share predictive information.</p>
<div class="solo">
{figure("19_feature_importance.png", "Figure 19. Top transformed predictors from the fitted Random Forest.")}
</div>
<h3>All encoded features and a reduced feature set</h3>
<p>The reduced pipeline used <code>SelectKBest</code> to keep {selection['k']} encoded features. The selector is fitted within supervised training. The table reports held-out results for both pipelines.</p>
{selection_table}
{selection_note}
<div class="callout"><p><strong>Feature timing matters.</strong> UCI describes PageValues as a transaction-related page metric [1]. Reproducing the recorded-session benchmark in an early-session setting requires verifying that this feature and the duration aggregates are available at the prediction cutoff.</p></div>
{diagnostic_note}
</article>

<article>
<p class="kicker">Unsupervised learning</p>
<h2>11. K-Means segmentation</h2>
<p>K-Means groups sessions using {len(clustering['features_used'])} standardized behavioral inputs. The fitted scaler and centroids use training rows. <code>Revenue</code> is excluded from distance calculations and added after assignment to describe purchase rates.</p>
<p>The notebook checks elbow inertia and silhouette scores for k = 2 to 8 on standardized training data [5]. It selects the largest k that preserves at least 85% of the highest silhouette score. The selected k = {cluster_k} has a silhouette of {cluster_silhouette:.3f}. The maximum is {best_silhouette:.3f} at k = {best_k}.</p>
<div class="solo cluster-plots">
{figure("20_elbow_silhouette.png", "Figure 20. Inertia and silhouette across candidate cluster counts.")}
{figure("21_cluster_sizes_and_purchase_rate.png", "Figure 21. Segment sizes and observed purchase rates.")}
</div>
<h3>Profiles across {summary['rows_after_cleaning']:,} cleaned sessions</h3>
{segment_table}
<p><strong>{text(segments[0]['name'])}</strong> has the highest observed purchase rate ({segments[0]['purchase_rate_pct']:.1f}%). <strong>{text(segments[-1]['name'])}</strong> has the lowest ({segments[-1]['purchase_rate_pct']:.1f}%). Pages, duration and bounce rate in the table are within-segment averages. Segment labels describe session patterns and can be assigned to new inputs with the saved pipeline.</p>
</article>

<article>
<p class="kicker">Business interpretation</p>
<h2>12. Actionable insights</h2>
<p>These actions are proposals to test. The supporting results describe the study sample and model.</p>
<div class="insights">{insight_html}</div>
</article>

<article>
<p class="kicker">Limitations and application</p>
<h2>13. Limitations and future work</h2>
<ul>
<li>The dataset covers one year with ten represented months. Anonymous codes and unavailable user histories limit interpretation and longitudinal analysis.</li>
<li>The random split measures performance within this dataset. Performance on a future period or a different shop requires separate validation.</li>
<li>PageValues has transaction-related provenance, and the durations are full-session aggregates. The study is a recorded-session benchmark. Score calibration, decision value and the causal effects of interventions are unmeasured.</li>
<li>K-Means depends on scaled Euclidean distance. Visitors near boundaries may have characteristics of more than one segment.</li>
</ul>
{table(("Priority", "Implementation", "Evaluation"), [
        ("1. Verify feature timing", "Build pre-checkout features with audited timestamps. Compare a version excluding PageValues.", "Measure average precision and F1 at several early-session cutoffs on a later time window."),
        ("2. Calibrate and set a threshold", "Fit calibration and choose a threshold with validation data plus expected contact costs.", "Check Brier score, calibration curves and net value on a separate test period."),
        ("3. Assess transfer and impact", "Collect data from a later period or another store. Run a randomized pilot on one business action.", "Measure model drift and confidence intervals for incremental purchases in the pilot."),
        ], "summary")}
<p>Feature timing comes first because it determines whether an estimate can support an intervention. Calibration follows once the eligible inputs are fixed. A pilot has higher data and operational requirements and tests whether an action changes outcomes.</p>

<h2>14. Smart Data Mining Assistant</h2>
<p>The Streamlit assistant sends the question, recent conversation and saved aggregate evidence from <code>reports/assistant_context.json</code> to OpenRouter [6]. Its prompt instructs it to use that evidence, identify gaps and distinguish observed results from model estimates. Local configuration uses <code>OPENROUTER_API_KEY</code> and <code>OPENROUTER_MODEL</code>.</p>
<p>The demonstration questions cover leading predictors, the highest-purchasing segment and held-out classifier performance. Saved results provide reference answers for each. Local error-path tests covered missing credentials, rejected credentials, timeouts, rate limits and invalid responses. Interactive use requires an OpenRouter model that supports chat completions.</p>
<p>All three live answers matched the saved evidence using <code>openrouter/free</code>. The configured batch model returned HTTP 404 for interactive chat.</p>
</article>

<article>
<p class="kicker">Simulation and conclusion</p>
<h2>15. What-If Analysis</h2>
<p>The simulator starts from a typical session built using training medians and categorical modes. Sliders, dropdowns and presets change selected attributes. The app recalculates the engineered features, runs the same saved pipeline on both sessions and displays the estimated probabilities with a side-by-side chart.</p>
{scenarios}
<p>Differences are calculated before rounding displayed probabilities. A change in the model estimate does not establish a causal effect on purchasing.</p>

<h2>16. Conclusion</h2>
<p>The {text(final['name'])} achieves held-out F1 of {metrics['F1']:.4f} and PR-AUC of {metrics['PR_AUC']:.4f}. The clustering pipeline summarizes behavior in {cluster_k} groups. The notebook reproduces the evidence, and Streamlit makes predictions, segmentation, interpretation and scenario comparison available in one interface. Prospective use requires feature-timing checks and validation on newer sessions.</p>
<p>Run the app locally with <code>python -m streamlit run app/app.py</code>. The README gives the Community Cloud configuration. Public deployment was untested.</p>

<h2>17. References</h2>
<ol class="refs">
<li>Sakar, C. &amp; Kastro, Y. (2018). <em>Online Shoppers Purchasing Intention Dataset</em>. UCI Machine Learning Repository. CC BY 4.0. <a href="https://doi.org/10.24432/C5F88Q">doi:10.24432/C5F88Q</a>.</li>
<li>Sakar, C. O., Polat, S. O., Katircioglu, M., &amp; Kastro, Y. (2019). <em>Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks</em>. Neural Computing and Applications, 31, 6893-6908. <a href="https://doi.org/10.1007/s00521-018-3523-0">doi:10.1007/s00521-018-3523-0</a>.</li>
<li>scikit-learn. <a href="https://scikit-learn.org/stable/common_pitfalls.html">Common pitfalls and recommended practices</a>.</li>
<li>scikit-learn. <a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html">Average precision score</a>.</li>
<li>scikit-learn. <a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html">Silhouette score</a>.</li>
<li>OpenRouter. <a href="https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion">Create a chat completion</a>.</li>
</ol>
<p class="refs">Project evidence comes from <code>notebooks/Data_Mining_Final_Project.ipynb</code>, the exported figures and tables, and the shipped joblib pipelines.</p>
</article>
</body></html>
"""


def find_browser():
    override = os.getenv("REPORT_BROWSER")
    if override:
        return Path(override).resolve(strict=True)
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge"):
        executable = shutil.which(name)
        if executable:
            return Path(executable)
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path.home() / "AppData/Local/Google/Chrome/Application/chrome.exe",
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("Install Chrome, Chromium or Edge, or set REPORT_BROWSER to its path.")


def main():
    browser = find_browser()
    html = build_html()
    output = REPORT_DIR / "final_project_report.pdf"
    with tempfile.TemporaryDirectory(prefix="aie323-report-", ignore_cleanup_errors=True) as temp:
        temp_dir = Path(temp)
        html_path = temp_dir / "report.html"
        pdf_path = temp_dir / output.name
        html_path.write_text(html, encoding="utf-8")
        command = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            "--no-pdf-header-footer",
            f"--user-data-dir={temp_dir / 'browser-profile'}",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        result = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=120)
        if result.returncode or not pdf_path.is_file():
            raise RuntimeError(f"Browser could not generate the PDF: {result.stderr.strip()}")
        with pdf_path.open("rb") as generated:
            if generated.read(5) != b"%PDF-":
                raise RuntimeError("The browser output does not have a valid PDF header.")
        shutil.copyfile(pdf_path, output)
    print(f"Wrote {output.relative_to(BASE_DIR)} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
