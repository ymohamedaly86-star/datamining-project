"""Build the project notebook (notebooks/Data_Mining_Final_Project.ipynb).

The notebook is generated from the cells below so that it stays easy to edit
and rebuild. Run:  python tools/build_notebook.py
"""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
NB_PATH = BASE_DIR / "notebooks" / "Data_Mining_Final_Project.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ---------------------------------------------------------------------------
# Section 1 - Introduction
# ---------------------------------------------------------------------------
md("""
# E-Commerce Purchase Prediction & Behavior Mining

**Course:** Data Mining - AIE323  
**Dataset:** UCI Online Shoppers Purchasing Intention Dataset  
**Main tools:** Python, pandas, scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit

---

## 1. Project overview

Online shops want to understand **which sessions tend to end in a purchase**.
This project evaluates recorded session data. Live scoring would require
features whose availability is verified at the time of prediction.

This project uses one year of real browsing sessions from an online shop. Each
row is one session, and the target column `Revenue` says if that session ended
with a purchase. We do a complete data mining workflow: explore the data,
prepare it, build classification models, tune the best model, study the most
important features, and group sessions into visitor segments with K-Means.
Finally the results power a Streamlit application with a What-If simulator and
an AI assistant.

## 2. Problem definition

**Classification problem:** given the browsing behaviour of a session
(number of pages, time on pages, bounce and exit rates, page value, month,
visitor type, weekend, ...), predict `Revenue` = True or False.

**Clustering problem (unsupervised):** group sessions into behavioural segments
without looking at the target.

## 3. Project objectives

1. Understand the dataset and its quality (missing values, duplicates, outliers).
2. Find behaviour patterns linked to purchases with EDA.
3. Build and compare several classification models with correct preprocessing
   and no data leakage.
4. Tune the most suitable model and report honest test metrics.
5. Explain which features matter most for prediction.
6. Segment visitors with K-Means and describe each segment.
7. Turn the results into concrete business insights.
8. Save the models and results for a Streamlit application (deployment, AI
   assistant, What-If simulator).

## 4. Business importance

* Purchases are rare (about 15%). A model that always says "no purchase" looks
  84% accurate but is useless.
* Good targeting costs money. False positives (we predict a purchase that does
  not happen) waste a promotion. False negatives (we miss a buyer) lose a sale
  and a customer touchpoint.
* Segments help the marketing team choose a message per group (for example:
  re-engage people who leave quickly, reward high-value browsers).

## 5. Main tasks

| Step | Task |
|---|---|
| 1 | Load and understand the data |
| 2 | Exploratory Data Analysis (EDA) |
| 3 | Data preparation (missing values, duplicates, outliers, encoding, scaling) |
| 4 | Feature engineering |
| 5 | Stratified train/test split |
| 6 | Baseline + 3 classification models |
| 7 | Evaluation (accuracy, precision, recall, F1, ROC-AUC, PR-AUC) |
| 8 | Hyperparameter tuning with GridSearchCV |
| 9 | Feature importance and feature selection |
| 10 | K-Means visitor segmentation |
| 11 | Business insights, limitations, future work |
| 12 | Save models and evidence for the application |

## 6. Expected outcomes

* A trained Random Forest pipeline that estimates the purchase probability of a
  session.
* A clear comparison of four models with honest test metrics.
* Behavioural segments with business meanings.
* Saved models + JSON/CSV evidence files used by the Streamlit app.
* At least five evidence-based business insights.
""")

# ---------------------------------------------------------------------------
# Section 2 - Imports
# ---------------------------------------------------------------------------
md("""
## Section 2 - Import libraries

We only import what we need:

* `pandas` / `numpy` - tables and numbers.
* `matplotlib` / `seaborn` - charts.
* `scikit-learn` - preprocessing, models, metrics, clustering.
* `joblib` - save and load models.
* `json` - save results for the Streamlit application.

We set `RANDOM_STATE = 42` so every run gives the same result (reproducibility).
""")

code("""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn

from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold, cross_validate, cross_val_score,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
    silhouette_score,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
pd.set_option("display.max_columns", 100)

print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
""")

md("""
### 2.1 Folders

The notebook lives in `notebooks/`, so the project folder is one level up.
We create the output folders if they do not exist, and we look for the dataset
in `data/` first. The original dataset file is never modified.
""")

code("""
BASE_DIR = Path.cwd()
if BASE_DIR.name == "notebooks":
    BASE_DIR = BASE_DIR.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIG_DIR = REPORT_DIR / "figures"

for folder in [DATA_DIR, MODEL_DIR, REPORT_DIR, FIG_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

possible_paths = [
    DATA_DIR / "online_shoppers_intention.csv",
    BASE_DIR / "online_shoppers_intention.csv",
    BASE_DIR.parent / "online_shoppers_intention.csv",
]
DATA_PATH = next((p for p in possible_paths if p.exists()), None)

print("Dataset located:", DATA_PATH.name if DATA_PATH else "no local copy")
""")

md("""
If the dataset is missing, the next cell downloads the official UCI file (only
used when the file is not found). We keep the downloaded copy inside `data/`.
""")

code("""
# Fallback: download the official UCI dataset only if it is missing.
if DATA_PATH is None:
    import io, zipfile, requests
    url = "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip"
    print("Dataset not found. Downloading from UCI ...")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extract("online_shoppers_intention.csv", DATA_DIR)
    DATA_PATH = DATA_DIR / "online_shoppers_intention.csv"
    print("Saved:", DATA_PATH)

print("Ready to use:", DATA_PATH.exists())
""")

# ---------------------------------------------------------------------------
# Section 3 - Dataset understanding
# ---------------------------------------------------------------------------
md("""
## Section 3 - Dataset loading and understanding

### The attributes (from the UCI documentation)

| Feature | Type | Meaning |
|---|---|---|
| Administrative | numeric | pages in the "administrative" area |
| Administrative_Duration | numeric | seconds spent on those pages |
| Informational | numeric | pages in the "informational" area |
| Informational_Duration | numeric | seconds spent on those pages |
| ProductRelated | numeric | pages about products |
| ProductRelated_Duration | numeric | seconds spent on product pages |
| BounceRates | numeric (0-1) | average bounce rate of visited pages |
| ExitRates | numeric (0-1) | average exit rate of visited pages |
| PageValues | numeric | average value of the visited pages (key metric) |
| SpecialDay | numeric (0-1) | closeness of the visit to a special day |
| Month | categorical | month of the visit |
| OperatingSystems | categorical code | visitor operating system |
| Browser | categorical code | visitor browser |
| Region | categorical code | visitor region |
| TrafficType | categorical code | how the visitor arrived |
| VisitorType | categorical | New / Returning / Other visitor |
| Weekend | boolean | visit on a weekend |
| **Revenue** | boolean | **target: purchase happened** |

**Numeric vs categorical:** counts, durations, rates and PageValues are numeric.
`Month`, `VisitorType`, `Weekend` are real categories. `OperatingSystems`,
`Browser`, `Region` and `TrafficType` are integer *codes* for categories (an OS
"2" is not "more" than OS "1"), so we treat them as categorical too.
""")

code("""
df = pd.read_csv(DATA_PATH)
raw_rows, raw_columns = df.shape

print("Shape (rows, columns):", df.shape)
print("\\nColumn names:")
print(list(df.columns))
""")

code("""
# First rows (a quick look at the raw values)
df.head()
""")

code("""
# Last rows
df.tail()
""")

code("""
# Data types of every column
df.dtypes.to_frame("dtype")
""")

md("""
**Interpretation.** The data loaded correctly: 12,330 sessions and 18 columns.
The types match the dataset description. `Weekend` and `Revenue` are booleans,
`Month` and `VisitorType` are text, and the rest are numbers.
""")

code("""
# Basic cleanness checks
print("Missing values per column:")
print(df.isnull().sum())
print("\\nTotal missing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print("\\nTarget values and counts:")
print(df["Revenue"].value_counts())
print("\\nTarget rate (%):")
print((df["Revenue"].value_counts(normalize=True) * 100).round(2))
""")

md("""
**Interpretation.** There are **no missing values** (we still build imputers in
the preprocessing step, because real deployment data can be incomplete). There
are **125 duplicate rows**. The target is imbalanced: about 84.5% of sessions
have no purchase and only about 15.5% have a purchase. This imbalance explains
why we later report precision, recall, F1 and PR-AUC next to accuracy.
""")

code("""
# Statistical summary of the numeric columns
df.describe().round(2)
""")

code("""
# Summary of the categorical / boolean columns
df.describe(include=["object", "bool"]).T
""")

code("""
# How many unique values each categorical column has
for col in ["Month", "VisitorType", "OperatingSystems", "Browser", "Region",
            "TrafficType", "Weekend"]:
    print(f"{col:18s} unique values: {df[col].nunique():3d} -> {sorted(df[col].astype(str).unique())}")
""")

md("""
**Interpretation.** Durations are very skewed: many sessions have 0 seconds on
some page types, while a few sessions are very long. `PageValues` is 0 for most
sessions, which is expected because most pages have no assigned monetary value.
`Month` has 10 values (no January and no April in this dataset year), and most
visitors are returning visitors. These observations guide the EDA and the
outlier discussion below.
""")

# ---------------------------------------------------------------------------
# Section 4 - EDA
# ---------------------------------------------------------------------------
md("""
## Section 4 - Exploratory Data Analysis (EDA)

We answer 13 analytical questions with 13 charts. Every chart has a title and
axis labels, and we interpret it right after it.

Two small helpers are used everywhere:
* `purchase_rate()` - purchase rate (%) and number of sessions for a group.
* `save_chart()` - save the figure to `reports/figures/` and show it.
""")

code("""
def purchase_rate(column):
    \"\"\"Purchase rate (%) and session count per value of a column.\"\"\"
    table = df.groupby(column)["Revenue"].agg(["mean", "count"])
    table["mean"] = (table["mean"] * 100).round(1)
    table = table.rename(columns={"mean": "PurchaseRate", "count": "Sessions"})
    return table.sort_values("PurchaseRate", ascending=False)


def save_chart(name):
    \"\"\"Save the current figure in reports/figures and show it.\"\"\"
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.show()
""")

md("### Chart 1 - Revenue distribution: how imbalanced is the target?")
code("""
counts = df["Revenue"].value_counts().sort_index()
labels = ["No purchase (False)", "Purchase (True)"]
colors = ["#a8b8c8", "#2e7d32"]

plt.figure(figsize=(6, 4))
bars = plt.bar(labels, counts.values, color=colors)
for bar, value in zip(bars, counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 150,
             f"{value:,}\\n({value / len(df) * 100:.1f}%)", ha="center", fontsize=10)
plt.title("Revenue distribution: purchases are a minority class")
plt.xlabel("Session outcome")
plt.ylabel("Number of sessions")
plt.ylim(0, counts.max() * 1.2)
save_chart("01_revenue_distribution")
""")

md("""
**Interpretation.** About 85% of sessions do not end in a purchase. A model that
always predicts "no purchase" would reach about 84.5% accuracy but would never
find a buyer. This is why all later models use `class_weight="balanced"` and why
we look at recall, F1 and PR-AUC, not only accuracy.
""")

md("### Chart 2 - Purchases by month: does the season matter?")
code("""
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
month_order = [m for m in MONTH_ORDER if m in df["Month"].unique()]   # calendar order in the data
month_stats = df.groupby("Month")["Revenue"].agg(["mean", "count"]).reindex(month_order)

plt.figure(figsize=(9, 4))
sns.barplot(x=month_stats.index, y=month_stats["mean"] * 100, color="#5c6bc0")
plt.title("Purchase rate by month")
plt.xlabel("Month")
plt.ylabel("Purchase rate (%)")
plt.xticks(rotation=0)
for i, value in enumerate(month_stats["mean"] * 100):
    plt.text(i, value + 0.3, f"{value:.1f}%", ha="center", fontsize=8)
save_chart("02_purchase_rate_by_month")
""")

md("""
**Interpretation.** November has the highest purchase rate, while May has
the highest session volume. February has a low rate in a small sample. Check
whether the monthly patterns repeat on newer data before scheduling promotions.
""")

md("### Chart 3 - Purchase rate by visitor type")
code("""
visitor_stats = purchase_rate("VisitorType")
plt.figure(figsize=(6, 4))
sns.barplot(data=visitor_stats.reset_index(), x="VisitorType", y="PurchaseRate",
            color="#00897b")
plt.title("Purchase rate by visitor type")
plt.xlabel("Visitor type")
plt.ylabel("Purchase rate (%)")
for i, row in enumerate(visitor_stats.itertuples()):
    plt.text(i, row.PurchaseRate + 0.3, f"{row.PurchaseRate:.1f}%", ha="center", fontsize=9)
save_chart("03_purchase_rate_by_visitor_type")
""")

md("""
**Interpretation.** New visitors convert at a clearly higher rate than returning
visitors. Returning visitors are far more numerous - they browse often but buy
rarely. A shop should not assume that loyal traffic is buying traffic; returning
visitors may need a stronger reason to convert.
""")

md("### Chart 4 - Weekend versus weekday purchases")
code("""
weekend_stats = purchase_rate("Weekend").reindex([False, True])
plt.figure(figsize=(5, 4))
plt.bar(["Weekday", "Weekend"], weekend_stats["PurchaseRate"], color="#f57c00")
plt.title("Purchase rate: weekend vs weekday")
plt.xlabel("Visit period")
plt.ylabel("Purchase rate (%)")
for i, row in enumerate(weekend_stats.itertuples()):
    plt.text(i, row.PurchaseRate + 0.3, f"{row.PurchaseRate:.1f}%", ha="center", fontsize=9)
save_chart("04_purchase_rate_weekend")
""")

md("""
**Interpretation.** Weekend sessions convert slightly more often than weekday
sessions (17.4% versus 14.9%), although weekend traffic is a much smaller part
of the data. The difference is modest, so the feature is kept but should not be
over-interpreted; the model can decide how much it helps.
""")

md("### Chart 5 - PageValues distribution for purchasers and non-purchasers")
code("""
plt.figure(figsize=(8, 4))
bins = np.linspace(0, df["PageValues"].max(), 51)
page_value_groups = [df.loc[df["Revenue"] == value, "PageValues"] for value in (False, True)]
plt.hist(page_value_groups, bins=bins, label=["No purchase", "Purchase"],
         color=["#90a4ae", "#2e7d32"], alpha=0.75, log=True)
plt.legend()
plt.title("PageValues distribution by session outcome (log count scale)")
plt.xlabel("PageValues")
plt.ylabel("Number of sessions (log scale)")
save_chart("05_pagevalues_distribution")
""")

md("""
**Interpretation.** Most sessions have `PageValues = 0`. Higher values occur
more frequently among purchasers. UCI describes the values as an analytics
metric linked to transactions. Check the provenance and calculation window
before using it for early predictions. Zero is a meaningful value, so we keep it.
""")

md("### Chart 6 - BounceRates distribution")
code("""
plt.figure(figsize=(8, 4))
sns.histplot(df["BounceRates"], bins=40, color="#7e57c2")
plt.title("Distribution of BounceRates")
plt.xlabel("Bounce rate (share of single-page visits)")
plt.ylabel("Number of sessions")
save_chart("06_bounce_rates")
""")

md("""
**Interpretation.** BounceRates are strongly concentrated near zero with a long
tail up to 0.2. A high bounce rate means visitors leave after one page, which
cannot end in a purchase. The variable is useful but highly skewed, so scaling
matters for Logistic Regression.
""")

md("### Chart 7 - ExitRates distribution")
code("""
plt.figure(figsize=(8, 4))
sns.histplot(df["ExitRates"], bins=40, color="#8d6e63")
plt.title("Distribution of ExitRates")
plt.xlabel("Exit rate (share of visits that leave the site from a page)")
plt.ylabel("Number of sessions")
save_chart("07_exit_rates")
""")

md("""
**Interpretation.** ExitRates peak around 0.02-0.05 and have a wide tail. Exit
rate and bounce rate are related but not identical, and both are strongly
negative for conversion: sessions that end early rarely buy.
""")

md("### Chart 8 - Product pages versus time spent on product pages")
code("""
sample = df.sample(n=3000, random_state=RANDOM_STATE)
plt.figure(figsize=(8, 5))
sns.scatterplot(data=sample, x="ProductRelated", y="ProductRelated_Duration",
                hue="Revenue", alpha=0.6, palette={False: "#90a4ae", True: "#2e7d32"})
plt.ylim(0, 8000)
plt.title("Product pages vs product-page duration (3,000 random sessions)")
plt.xlabel("Number of product-related pages")
plt.ylabel("Time on product pages (seconds)")
save_chart("08_product_pages_vs_duration")
""")

md("""
**Interpretation.** There is a clear positive relation: more product pages come
with more time. Purchases (green) cluster among sessions with more pages and
longer time, but many long sessions still end without a purchase. Behaviour
alone is not a guarantee. The vertical axis is limited to 8,000 seconds so the
plot stays readable; the few very long sessions are hidden, not deleted.
""")

md("### Chart 9 - Correlation of the numeric features")
code("""
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
corr = df[numeric_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
plt.title("Correlation heatmap of numeric features")
plt.xlabel("Feature")
plt.ylabel("Feature")
save_chart("09_correlation_heatmap")
""")

md("""
**Interpretation.** Page counts and their durations are strongly correlated
(0.86 for ProductRelated, 0.60 for Administrative), so they carry overlapping
information. BounceRates and ExitRates are also strongly correlated (0.91). The
target `Revenue` is not in this heatmap because it is boolean; the model section
measures its relation to features more directly. High correlation is not a
problem for tree models, but it can make Logistic Regression coefficients
harder to interpret. We keep all features and explain this limitation later.
""")

md("### Chart 10 - Purchase behaviour across traffic types (10 largest)")
code("""
traffic_counts = df["TrafficType"].value_counts().head(10)
traffic_stats = purchase_rate("TrafficType").loc[traffic_counts.index]

plt.figure(figsize=(9, 4))
sns.barplot(x=traffic_stats.index.astype(str), y=traffic_stats["PurchaseRate"],
            color="#26a69a")
plt.title("Purchase rate for the 10 most common traffic types")
plt.xlabel("Traffic type code")
plt.ylabel("Purchase rate (%)")
for i, row in enumerate(traffic_stats.itertuples()):
    plt.text(i, row.PurchaseRate + 0.3, f"{row.PurchaseRate:.1f}%", ha="center", fontsize=8)
save_chart("10_purchase_rate_by_traffic")
""")

md("""
**Interpretation.** Purchase rates differ strongly between traffic sources, from
5.8% to 27.7% among the 10 largest types. This suggests that the
acquisition channel matters: some sources bring visitors with higher intent.
Because the codes are anonymous, the business should first map codes to its own
marketing channels before acting on this chart.
""")

md("### Chart 11 - Session length: purchasers versus non-purchasers")
code("""
df["_SessionSeconds"] = (df["Administrative_Duration"] + df["Informational_Duration"]
                         + df["ProductRelated_Duration"])

plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="Revenue", y="_SessionSeconds", color="#42a5f5")
plt.ylim(0, 4000)
plt.xticks([0, 1], ["No purchase", "Purchase"])
plt.title("Total session time by session outcome")
plt.xlabel("Session outcome")
plt.ylabel("Total time on pages (seconds)")
save_chart("11_session_time_by_outcome")
""")

md("""
**Interpretation.** Purchasers spend visibly more time on pages. The medians
differ clearly even though both groups have long tails. The axis is cut at
4,000 seconds for readability. These are completed-session totals. An early
model would need time measured at a defined point during the session.
""")

md("### Chart 12 - Purchase rate by visitor type and month")
code("""
pivot = df.pivot_table(index="VisitorType", columns="Month", values="Revenue",
                       aggfunc="mean") * 100
pivot = pivot.reindex(columns=month_order)

plt.figure(figsize=(10, 3.8))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Purchase rate (%)"})
plt.title("Purchase rate (%) by visitor type and month")
plt.xlabel("Month")
plt.ylabel("Visitor type")
save_chart("12_visitor_type_month_heatmap")
""")

md("""
**Interpretation.** The strongest combination is New visitors in November
(highest rate in the chart), while Returning visitors stay low in most months.
Small cells (visitors of type "Other") rest on few sessions and should be read
carefully. The heatmap shows that visitor type and month interact, which is why
the model receives both features.
""")

md("### Chart 13 - Average page counts by outcome and page type")
code("""
mean_pages = df.groupby("Revenue")[["Administrative", "Informational", "ProductRelated"]].mean()

plt.figure(figsize=(7, 4))
mean_pages.plot(kind="bar", ax=plt.gca(), color=["#5c6bc0", "#26a69a", "#ef5350"])
plt.title("Average number of pages per page type, by outcome")
plt.xlabel("Session outcome")
plt.ylabel("Average page count")
plt.xticks([0, 1], ["No purchase", "Purchase"], rotation=0)
plt.legend(title="Page type")
save_chart("13_average_pages_by_outcome")
""")

md("""
**Interpretation.** Purchasers visit far more product pages on average (about
48 versus 29) and slightly more administrative pages. Product pages are the
core of the shopping journey. Average differences are informative, but averages
hide the wide spread that Chart 8 shows, so the model uses the full
distributions.

**EDA summary:** PageValues, exit rate, bounce rate, product page activity, time
on site, month and visitor type are the most promising signals. The target is
imbalanced. Duplicates and outliers still need a decision (next section).
""")

# ---------------------------------------------------------------------------
# Section 5 - Data preparation
# ---------------------------------------------------------------------------
md("""
## Section 5 - Data preparation

Steps, in order:

1. Duplicate records: investigate, then remove exact copies.
2. Missing values: none exist, but imputers stay in the pipeline so deployment
   data is handled the same way.
3. Data types: `Weekend` becomes a text category ("Weekend"/"Weekday") so the
   application can send the same values.
4. Outliers: count them, look at them, keep them (with a reason).
5. Encoding and scaling: inside a scikit-learn `Pipeline` +
   `ColumnTransformer`, **fitted on training data only** (Section 7).

The target column stays boolean; scikit-learn handles it.
""")

code("""
# 1) Duplicate rows
duplicates_removed = int(df.duplicated().sum())
print("Duplicate rows before:", duplicates_removed)
duplicates_sample = df[df.duplicated()].head(3)
display(duplicates_sample)

df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)

# 2) Missing values (informational)
missing_values = int(df.isnull().sum().sum())
print("Missing values after cleaning:", missing_values)

# 3) Weekend -> readable category (keeps deployment inputs identical)
df["Weekend"] = df["Weekend"].map({True: "Weekend", False: "Weekday"})
print(df["Weekend"].value_counts())
""")

md("""
**Decision.** We remove 125 repeated rows to avoid weighting identical records
multiple times or splitting them across train and test. Matching records can
come from distinct sessions because no identifiers are provided. The data have
no missing values, so no values are filled here.
""")

code("""
# 4) Outlier check with the IQR rule (report only, no deletion)
outlier_rows = []
for col in ["Administrative_Duration", "Informational_Duration",
            "ProductRelated_Duration", "PageValues", "BounceRates", "ExitRates"]:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = int(((df[col] < low) | (df[col] > high)).sum())
    outlier_rows.append({"feature": col, "outliers": count,
                         "share_%": round(count / len(df) * 100, 2)})

outlier_table = pd.DataFrame(outlier_rows)
outlier_table
""")

code("""
# Visual check of the most skewed feature
plt.figure(figsize=(8, 4))
sns.boxplot(x=df["ProductRelated_Duration"], color="#ffb74d")
plt.title("ProductRelated_Duration: many high outliers")
plt.xlabel("Time on product pages (seconds)")
plt.ylabel("")
save_chart("14_outlier_boxplot")
""")

md("""
**Decision on outliers.** Durations and PageValues have many high values (up to
about 64,000 seconds and 360 in PageValues). These can represent highly engaged
sessions, and there is no evidence of entry errors, so we retain them. Tree
splits are insensitive to monotonic rescaling. StandardScaler makes inputs to
Logistic Regression comparable in scale and remains sensitive to extremes.
""")

code("""
# Quick check of the target balance after cleaning (needed for modeling choices)
target_counts = df["Revenue"].value_counts()
print(target_counts)
print("Purchase share: {:.2%}".format(target_counts[True] / len(df)))
""")

md("""
**Interpretation.** After removing duplicates, 12,205 sessions remain with about
15.6% purchases. The imbalance is mild-to-moderate: not extreme enough for
resampling, but strong enough that class weights and recall-focused metrics are
needed. We therefore use `class_weight="balanced"` and do **not** use SMOTE,
which keeps the pipeline simple and avoids extra leakage risk.
""")

# ---------------------------------------------------------------------------
# Section 6 - Feature engineering
# ---------------------------------------------------------------------------
md("""
## Section 6 - Feature engineering

Three new features are added. Each one summarises behaviour that the raw columns
only show in parts:

* `TotalPages` = Administrative + Informational + ProductRelated pages.
  A single measure of how much the visitor explored.
* `TotalDuration` = sum of the three duration columns. Total time on site.
* `AvgDurationPerPage` = TotalDuration / TotalPages. Tells "long but focused"
  apart from "short and shallow". We avoid division by zero with `np.where`.

These are simple row-wise calculations, so they cannot leak information from the
test set.
""")

code("""
df["TotalPages"] = (df["Administrative"] + df["Informational"]
                    + df["ProductRelated"])
df["TotalDuration"] = (df["Administrative_Duration"] + df["Informational_Duration"]
                       + df["ProductRelated_Duration"])
df["AvgDurationPerPage"] = np.where(df["TotalPages"] > 0,
                                    df["TotalDuration"] / df["TotalPages"], 0.0)

# Remove the temporary helper column used in Chart 11
df = df.drop(columns=["_SessionSeconds"])

df[["Administrative", "Informational", "ProductRelated", "TotalPages",
    "TotalDuration", "AvgDurationPerPage"]].describe().round(2)
""")

code("""
# Do the new features separate buyers from non-buyers?
df.groupby("Revenue")[["TotalPages", "TotalDuration", "AvgDurationPerPage"]].mean().round(2)
""")

md("""
**Interpretation.** Purchasers visit more pages and spend more total time
on the site on average. Average duration per page shows a smaller difference.
The features summarise several aspects of a recorded session.
""")

# ---------------------------------------------------------------------------
# Section 7 - Split
# ---------------------------------------------------------------------------
md("""
## Section 7 - Train/test split

We split the data **before** any learned transformation. The training split
supports fitting and cross-validation. The 20% test split is used to report
metrics and inspect prediction behaviour.

**Stratified** split: the 15.6% purchase rate is kept in both parts. Without
stratification a random split could give noticeably different purchase shares
and make the evaluation unfair.

80% training (for fitting and cross-validation) / 20% test (final check).
""")

code("""
# Feature lists used by the preprocessing pipeline
numeric_features = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "TotalPages", "TotalDuration", "AvgDurationPerPage",
]

categorical_features = [
    "Month", "VisitorType", "OperatingSystems", "Browser", "Region",
    "TrafficType", "Weekend",
]

X = df[numeric_features + categorical_features].copy()
y = df["Revenue"].astype(int)   # 0 = no purchase, 1 = purchase

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

assert set(X_train.index).isdisjoint(X_test.index)
print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Purchase rate - train: {:.2%} | test: {:.2%}".format(y_train.mean(), y_test.mean()))
""")

md("""
**Interpretation.** The two parts have almost the same purchase rate (about
15.6%), so the stratification worked. From now on, everything that "learns"
(imputers, scaler, encoder, models, feature selection, tuning) sees only
`X_train`.
""")

# ---------------------------------------------------------------------------
# Section 8 - Models
# ---------------------------------------------------------------------------
md("""
## Section 8 - Classification models

We compare four estimators with the **same** split and the **same**
preprocessing structure:

| Model | Why |
|---|---|
| `DummyClassifier` (most frequent) | Baseline: shows what "no model" achieves |
| `Logistic Regression` | Simple linear model, easy to explain |
| `Decision Tree` (depth 6) | Non-linear rules, easy to visualise, depth limited to avoid overfitting |
| `Random Forest` (200 trees) | Strong general-purpose model for tabular data |

Preprocessing is built once per model inside a `Pipeline`:

* Numeric: median imputation -> `StandardScaler`.
* Categorical: most-frequent imputation -> `OneHotEncoder(handle_unknown="ignore")`.

`OneHotEncoder(handle_unknown="ignore")` also protects the deployed app: a
category that never appeared in training gets an all-zero encoding instead of an
error.

Class imbalance is handled with `class_weight="balanced"` (Logistic Regression,
Decision Tree, Random Forest).
""")

code("""
def make_preprocessor(numeric_columns=None):
    \"\"\"A fresh preprocessing block. A new one is needed for every pipeline.\"\"\"
    if numeric_columns is None:
        numeric_columns = numeric_features
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_features),
    ])


def build_pipeline(model, numeric_columns=None):
    \"\"\"Attach a model to a fresh preprocessing block.\"\"\"
    return Pipeline([("preprocess", make_preprocessor(numeric_columns)), ("model", model)])


models = {
    "Dummy (most frequent)": build_pipeline(DummyClassifier(strategy="most_frequent")),
    "Logistic Regression": build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    "Decision Tree": build_pipeline(
        DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=RANDOM_STATE)),
    "Random Forest": build_pipeline(
        RandomForestClassifier(n_estimators=200, class_weight="balanced",
                               random_state=RANDOM_STATE, n_jobs=-1)),
}
print("Models ready:", list(models))
""")

code("""
# Helper: evaluate a fitted model on any data and return the main metrics
def evaluate_model(model, X_data, y_true, name="model"):
    predictions = model.predict(X_data)
    probabilities = model.predict_proba(X_data)[:, 1]
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, predictions), 4),
        "Precision": round(precision_score(y_true, predictions, zero_division=0), 4),
        "Recall": round(recall_score(y_true, predictions), 4),
        "F1": round(f1_score(y_true, predictions), 4),
        "ROC_AUC": round(roc_auc_score(y_true, probabilities), 4),
        "PR_AUC": round(average_precision_score(y_true, probabilities), 4),
    }


# Fit every model on the training set only
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
training_cv = {}
fitted_models = {}
for name, pipeline in models.items():
    scores = cross_validate(
        pipeline, X_train, y_train, cv=cv, scoring=["f1", "average_precision"])
    training_cv[name] = {
        "F1": float(scores["test_f1"].mean()),
        "PR_AUC": float(scores["test_average_precision"].mean()),
    }
    pipeline.fit(X_train, y_train)
    fitted_models[name] = pipeline
    print("Trained:", name)

print("\\nAll models trained on", len(X_train), "sessions.")
display(pd.DataFrame.from_dict(training_cv, orient="index").round(4))
""")

md("""
**Interpretation.** Each model was trained on the training set only. The
preprocessing (imputers, scaler, encoder) was fitted inside the pipeline, so no
information from the test set reached the model.
""")

# ---------------------------------------------------------------------------
# Section 9 - Evaluation
# ---------------------------------------------------------------------------
md("""
## Section 9 - Model evaluation

Metrics used and what they mean for this project:

* **Accuracy** - share of correct predictions. Misleading when 84% of sessions
  are non-purchases.
* **Precision** - of the sessions we flag as buyers, how many really buy?
  Low precision = wasted promotions.
* **Recall** - of the real buyers, how many did we find? Low recall = missed
  sales.
* **F1** - balance of precision and recall (our main model-selection metric).
* **ROC-AUC** - how well the probability ranks buyers above non-buyers.
* **PR-AUC (average precision)** - the same idea focused on the rare positive
  class. This is the most honest single number for an imbalanced target.

All metrics come from actual predictions on the untouched test set.
""")

code("""
test_results = [evaluate_model(model, X_test, y_test, name)
                for name, model in fitted_models.items()]
comparison = pd.DataFrame(test_results).sort_values("F1", ascending=False).reset_index(drop=True)
comparison
""")

md("""
**Interpretation.** The dummy model has high accuracy (about 84%) and a recall of
zero because it always predicts no purchase. The three classifiers improve
recall and F1. PR-AUC above the 15.6% purchase rate means the models rank buyers
better than chance. Logistic Regression, the Decision Tree and the Random Forest
are close in F1 (0.62 to 0.64). The Random Forest has the best PR-AUC (0.728) and
ROC-AUC (0.925) and the highest precision (0.77), but its recall is only 0.52.
These are held-out comparisons. The Random Forest search below uses training
data and aims to improve the precision/recall balance.
""")

code("""
# Confusion matrices of all four models (1 = purchase)
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, (name, model) in zip(axes.ravel(), fitted_models.items()):
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    ax.set_title(name)
    ax.set_xlabel("Predicted purchase")
    ax.set_ylabel("Actual purchase")
save_chart("15_confusion_matrices")
""")

md("""
**Interpretation.** The dummy model puts every session in the "no purchase"
cell. The real models make some false positives (top-right cell) to reach the
buyers (bottom-right cell). The Decision Tree at depth 6 finds many buyers
(recall 0.86) but flags many non-buyers (precision 0.50). The untuned Random
Forest is the other way round: precise (0.77) but conservative (recall 0.52).
Tuning has to balance these two behaviours.
""")

code("""
# ROC curves (all real models on one plot)
plt.figure(figsize=(6.5, 5))
for name, model in fitted_models.items():
    if name.startswith("Dummy"):
        continue
    probabilities = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    auc = roc_auc_score(y_test, probabilities)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "--", color="grey", label="Random guess")
plt.title("ROC curves on the test set")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate (recall)")
plt.legend(loc="lower right", fontsize=8)
save_chart("16_roc_curves")
""")

code("""
# Precision-Recall curves (better view for an imbalanced target)
plt.figure(figsize=(6.5, 5))
for name, model in fitted_models.items():
    if name.startswith("Dummy"):
        continue
    probabilities = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    ap = average_precision_score(y_test, probabilities)
    plt.plot(recall, precision, label=f"{name} (PR-AUC = {ap:.3f})")

plt.axhline(y_test.mean(), color="grey", linestyle="--",
            label=f"Chance ({y_test.mean():.3f})")
plt.title("Precision-Recall curves on the test set")
plt.xlabel("Recall (share of buyers found)")
plt.ylabel("Precision (share of flagged sessions that buy)")
plt.legend(loc="upper right", fontsize=8)
save_chart("17_precision_recall_curves")
""")

md("""
**Interpretation.** The ROC curves of the three models are close (0.910 to 0.925),
which is typical when one feature dominates. The PR curve shows that the
Random Forest stays above the 15.6% baseline in the high-recall region. The
number of contacts a business can afford would determine acceptable precision.
""")

code("""
# Illustrate per-class metrics for the untuned model with highest training CV F1.
best_name = max(training_cv, key=lambda name: training_cv[name]["F1"])
print("Highest mean training CV F1 among untuned models:", best_name)
print()
print(classification_report(y_test, fitted_models[best_name].predict(X_test),
                            target_names=["No purchase", "Purchase"]))
""")

md("""
**Interpretation.** The report shows the per-class view. Recall for the purchase
class is much lower than for the non-purchase class, which is normal with 15.6%
positives. The macro and weighted averages differ, another sign that accuracy
alone is misleading.

**Metric choice for the project:** the Random Forest search optimises validation
**F1**. F1 balances precision and recall. PR-AUC contributes a threshold-free
view of ranking quality for the purchase class.
""")

# ---------------------------------------------------------------------------
# Section 10 - Tuning
# ---------------------------------------------------------------------------
md("""
## Section 10 - Hyperparameter tuning

We focus the tuning budget on the Random Forest, which can learn nonlinear
interactions and average across trees. The training cross-validation above
compares its ranking quality with the other models. The search optimises F1
using `GridSearchCV` with **3-fold StratifiedKFold** on the training split.

Parameters and why they matter:

| Parameter | Values | Effect |
|---|---|---|
| `n_estimators` | 150, 300 | more trees = steadier probabilities, slower |
| `max_depth` | 12, None | limits tree depth -> less overfitting |
| `min_samples_leaf` | 1, 3 | larger leaves = smoother, less overfit |

Scoring is F1, the project metric. The grid has 8 combinations x 3 folds = 24
fits on the training set. The search runs on one core (`n_jobs=1`), which avoids
memory problems on Windows and keeps the notebook reliable; it takes a minute
or two.
""")

code("""
param_grid = {
    "model__n_estimators": [150, 300],
    "model__max_depth": [12, None],
    "model__min_samples_leaf": [1, 3],
}

grid_search = GridSearchCV(
    # One worker keeps memory usage low on Windows.
    estimator=build_pipeline(RandomForestClassifier(
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1)),
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=1,
    verbose=0,
)

grid_search.fit(X_train, y_train)
print("Best parameters:", grid_search.best_params_)
print("Best cross-validation F1: {:.4f}".format(grid_search.best_score_))
""")

code("""
tuned_model = grid_search.best_estimator_

untuned_metrics = evaluate_model(fitted_models["Random Forest"], X_test, y_test,
                                 "Random Forest (untuned)")
tuned_metrics = evaluate_model(tuned_model, X_test, y_test, "Random Forest (tuned)")

tuning_comparison = pd.DataFrame([untuned_metrics, tuned_metrics])
tuning_comparison
""")

md("""
**Interpretation.** The comparison shows whether tuning helped on the test set.
The cross-validation F1 (on training data) is the number the search optimised;
the test numbers are the honest check. With `min_samples_leaf=3` the trees become
smoother, so the forest raises recall and F1 compared with the untuned version,
while accuracy and PR-AUC stay almost unchanged. The tuned forest is the main
deployment experiment and its parameters come from training-only CV.
""")

code("""
# Visual comparison of untuned vs tuned
plt.figure(figsize=(7, 4))
metrics_to_plot = ["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
positions = np.arange(len(metrics_to_plot))
width = 0.35

plt.bar(positions - width / 2, [untuned_metrics[m] for m in metrics_to_plot],
        width, label="Untuned", color="#90a4ae")
plt.bar(positions + width / 2, [tuned_metrics[m] for m in metrics_to_plot],
        width, label="Tuned", color="#2e7d32")
plt.xticks(positions, metrics_to_plot)
plt.title("Untuned vs tuned Random Forest on the test set")
plt.xlabel("Metric")
plt.ylabel("Score")
plt.legend()
save_chart("18_tuning_comparison")
""")

# ---------------------------------------------------------------------------
# Section 11 - Feature importance / selection
# ---------------------------------------------------------------------------
md("""
## Section 11 - Feature importance and feature selection

Random Forest importance = how much each feature reduces impurity across all
trees, averaged. It is a simple, built-in view of what the model uses. The
one-hot encoded categories appear as separate columns (for example
`cat__Month_Nov`), which we keep because they are easy to read.
""")

code("""
# Feature names after preprocessing
feature_names = tuned_model.named_steps["preprocess"].get_feature_names_out()
importances = tuned_model.named_steps["model"].feature_importances_

importance_table = (pd.DataFrame({"feature": feature_names, "importance": importances})
                    .sort_values("importance", ascending=False)
                    .reset_index(drop=True))
importance_table["feature"] = importance_table["feature"].str.replace("num__", "", regex=False)
importance_table["feature"] = importance_table["feature"].str.replace("cat__", "", regex=False)

importance_table.head(15)
""")

code("""
top_features = importance_table.head(15).iloc[::-1]

plt.figure(figsize=(8, 6))
plt.barh(top_features["feature"], top_features["importance"], color="#1565c0")
plt.title("Top 15 features by Random Forest importance")
plt.xlabel("Importance (mean decrease in impurity)")
plt.ylabel("Feature")
save_chart("19_feature_importance")
""")

md("""
**Interpretation.** PageValues dominates by a wide margin (0.36 versus 0.08 for
the next feature). After it come ExitRates, the engineered TotalDuration,
ProductRelated_Duration, TotalPages, AvgDurationPerPage, ProductRelated and
BounceRates. Month appears as Month_Nov and Month_May, and TrafficType enters
through one encoded level. This matches the EDA. Importance shows *use*, not
causation: PageValues helps the model because it is an internal value metric,
not because changing it coerces a purchase.
""")

code("""
# Cross-check: permutation importance on the test set (model-agnostic)
from sklearn.inspection import permutation_importance

perm = permutation_importance(tuned_model, X_test, y_test, n_repeats=5,
                              random_state=RANDOM_STATE, scoring="f1", n_jobs=1)

perm_table = (pd.DataFrame({"feature": X_test.columns, "importance": perm.importances_mean})
              .sort_values("importance", ascending=False).head(10).reset_index(drop=True))
perm_table.round(4)
""")

md("""
**Interpretation.** Permutation importance measures how much F1 drops when one
raw feature is shuffled. PageValues dominates (F1 drops by about 0.45), then
ExitRates, Month, Informational and TrafficType. It agrees with the built-in
importance on the leading features. Two methods with the same conclusion make
the finding more trustworthy. Note that related features can hide each other
when shuffled, because the model can use a correlated replacement.
""")

md("""
### Feature selection comparison

`SelectKBest` keeps the 20 best encoded features by ANOVA F-score. It sits
**inside** the pipeline, so it is fitted on training data only. We compare the
full and reduced forests on the same training folds and report both on the
held-out split. The reduced pipeline reuses the full forest's hyperparameters.
""")

code("""
k_best = 20

selected_pipeline = Pipeline([
    ("preprocess", make_preprocessor()),
    ("select", SelectKBest(score_func=f_classif, k=k_best)),
    ("model", RandomForestClassifier(
        **{key.replace("model__", ""): value
           for key, value in grid_search.best_params_.items()},
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
])

selected_pipeline.fit(X_train, y_train)
selected_cv_f1 = float(cross_val_score(
    selected_pipeline, X_train, y_train, cv=cv, scoring="f1").mean())
print(f"Training CV F1 (full): {grid_search.best_score_:.4f}")
print(f"Training CV F1 (selected): {selected_cv_f1:.4f}")

# Which features survived?
all_names = selected_pipeline.named_steps["preprocess"].get_feature_names_out()
keep_mask = selected_pipeline.named_steps["select"].get_support()
selected_features = [n.replace("num__", "").replace("cat__", "") for n, k in zip(all_names, keep_mask) if k]
print(f"Kept {len(selected_features)} features:")
print(selected_features)
""")

code("""
full_metrics = evaluate_model(tuned_model, X_test, y_test, f"All features ({len(feature_names)})")
selected_metrics = evaluate_model(selected_pipeline, X_test, y_test, f"Selected features ({k_best})")

selection_comparison = pd.DataFrame([full_metrics, selected_metrics])
selection_comparison
""")

md("""
**Interpretation.** The reduced pipeline uses fewer encoded columns and performs
similarly on the held-out set. The project deploys the main full-feature forest.
The reduced model illustrates the trade-off between feature count and test metrics.
""")

md("""
### Feature timing sensitivity

UCI describes PageValues as a transaction-associated analytics measure.
The CSV does not contain the calculation window or record whenever each value
first became available. We fit a diagnostic model using the same forest
parameters and all inputs except PageValues, then compare it on the same test
split. Other inputs still describe the completed session.

[UCI dataset documentation](https://doi.org/10.24432/C5F88Q)
""")

code("""
# Diagnostic refit excluding PageValues from the preprocessing inputs.
from sklearn.base import clone

without_page_values = build_pipeline(
    clone(tuned_model.named_steps["model"]),
    [col for col in numeric_features if col != "PageValues"],
)
without_page_values.fit(X_train, y_train)
timing_diagnostic = evaluate_model(
    without_page_values, X_test, y_test, "Tuned forest without PageValues",
)
pd.DataFrame([tuned_metrics, timing_diagnostic])
""")

# ---------------------------------------------------------------------------
# Section 12 - Clustering
# ---------------------------------------------------------------------------
md("""
## Section 12 - K-Means visitor segmentation

Goal: find groups of sessions with similar **behaviour**, without using the
target.

Rules we follow:
* `Revenue` is **not** an input. We compare purchase rates across segments only
  *after* clustering, as a description.
* Only behavioural numeric features are used (pages, durations, rates,
  PageValues, SpecialDay, plus the engineered totals).
* Features are standardised before K-Means, because it uses distances.
* The number of clusters is chosen from the Elbow curve and the Silhouette
  score, not assumed.
* The pipeline is fitted on the training rows and applied to all rows, then
  saved for the application.
""")

code("""
cluster_features = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "TotalPages", "TotalDuration", "AvgDurationPerPage",
]

cluster_data = df[cluster_features].copy()
cluster_data_train = cluster_data.loc[X_train.index]      # same training rows
cluster_data_test = cluster_data.loc[X_test.index]        # assignment check only
print("Clustering rows:", cluster_data.shape)
""")

code("""
# Elbow and silhouette for k = 2..8
k_values = list(range(2, 9))
inertias, silhouettes = [], []
cluster_data_scaled = StandardScaler().fit_transform(cluster_data_train)

for k in k_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels_train = km.fit_predict(cluster_data_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(cluster_data_scaled, labels_train, sample_size=5000,
                                        random_state=RANDOM_STATE))
    print(f"k={k}: inertia={km.inertia_:,.0f}  silhouette={silhouettes[-1]:.4f}")
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(k_values, inertias, marker="o", color="#1565c0")
axes[0].set_title("Elbow curve: inertia by number of clusters")
axes[0].set_xlabel("Number of clusters (k)")
axes[0].set_ylabel("Inertia (within-cluster sum of squares)")

axes[1].plot(k_values, silhouettes, marker="o", color="#2e7d32")
axes[1].set_title("Silhouette score by number of clusters")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Silhouette score")
save_chart("20_elbow_silhouette")
""")

code("""
# Selection rule, fixed in advance and easy to defend:
# 1. Find the best silhouette score.
# 2. Keep the k values that reach at least 85% of that best score.
# 3. Among them, take the largest k, because more segments give the business
#    more specific groups while the cluster quality stays close to the best.
best_score = max(silhouettes)
candidates = [k for k, score in zip(k_values, silhouettes) if score >= 0.85 * best_score]
best_k = max(candidates)
chosen_silhouette = silhouettes[k_values.index(best_k)]

print("Best silhouette score: {:.4f} at k = {}".format(best_score, k_values[int(np.argmax(silhouettes))]))
print("k values within 85% of the best:", candidates)
print(f"Chosen k: {best_k} (silhouette {chosen_silhouette:.4f})")
print("Silhouette scores:", dict(zip(k_values, [round(s, 4) for s in silhouettes])))
""")

md("""
**Interpretation.** The elbow curve shows how much tighter groups become as k
grows. The silhouette curve measures separation in the same standardised space
used by the deployed pipeline. The rule uses the largest k whose score reaches
85% of the maximum to retain more specific segments when separation is similar.
The chosen score and the peak score are both reported above.
""")

code("""
# Final clustering pipeline: scaling + K-Means, fitted on training rows
cluster_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("kmeans", KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)),
])
cluster_pipeline.fit(cluster_data_train)

# Assign every session (train and test) to a segment
df["Cluster"] = cluster_pipeline.predict(cluster_data)
print(df["Cluster"].value_counts().sort_index())
""")

code("""
# Cluster profiles: means of the behavioural features, size and observed purchase rate
profile_cols = ["TotalPages", "TotalDuration", "AvgDurationPerPage", "ProductRelated",
                "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
                "Administrative", "Informational", "SpecialDay"]

cluster_profile = df.groupby("Cluster")[profile_cols].mean().round(2)
cluster_profile["Sessions"] = df["Cluster"].value_counts().sort_index()
cluster_profile["Share_%"] = (cluster_profile["Sessions"] / len(df) * 100).round(1)
cluster_profile["PurchaseRate_%"] = (df.groupby("Cluster")["Revenue"].mean() * 100).round(1)

cluster_profile
""")

md("""
**Descriptive check (not an input).** The last column is the *observed* purchase
rate per segment. It was not used to build the segments; it only helps us see
which behaviour groups buy more often.
""")

code("""
# Give each segment a name based on its actual profile (simple, readable rules)
overall = df[profile_cols].mean()

def name_segment(row):
    \"\"\"Name a cluster from its measured behaviour compared to the whole data.\"\"\"
    if row["TotalPages"] < overall["TotalPages"] * 0.5 and row["BounceRates"] > overall["BounceRates"]:
        return "Quick Bouncers (low engagement)"
    if row["TotalPages"] > overall["TotalPages"] * 3:
        return "Heavy Explorers"
    if row["TotalPages"] > overall["TotalPages"] * 1.2 and row["PageValues"] > overall["PageValues"]:
        return "Product-Focused Browsers"
    if row["PageValues"] > overall["PageValues"] * 1.5 and row["TotalPages"] > overall["TotalPages"]:
        return "High-Value Engaged Visitors"
    return "Average Browsers"

cluster_names = {cluster: name_segment(row) for cluster, row in cluster_profile.iterrows()}

# Make names unique if two clusters match the same rule
used = {}
for cluster, name in list(cluster_names.items()):
    if name in used.values():
        used[cluster] = f"{name} (group {cluster})"
    else:
        used[cluster] = name
cluster_names = used

cluster_profile["SegmentName"] = [cluster_names[c] for c in cluster_profile.index]
df["SegmentName"] = df["Cluster"].map(cluster_names)
cluster_profile[["SegmentName", "Sessions", "Share_%", "PurchaseRate_%"]]
""")

code("""
# Cluster sizes and observed purchase rate
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.barplot(x=cluster_profile.index, y=cluster_profile["Sessions"],
            hue=cluster_profile.index, palette="viridis", legend=False, ax=axes[0])
axes[0].set_title("Segment sizes")
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Number of sessions")

sns.barplot(x=cluster_profile.index, y=cluster_profile["PurchaseRate_%"],
            hue=cluster_profile.index, palette="viridis", legend=False, ax=axes[1])
axes[1].set_title("Observed purchase rate by segment (descriptive)")
axes[1].set_xlabel("Cluster")
axes[1].set_ylabel("Purchase rate (%)")
save_chart("21_cluster_sizes_and_purchase_rate")
""")

md("""
**Interpretation.** The two panels show the difference between a segment's reach
and its historical conversion rate. Compare both before allocating marketing
effort: a high rate can come from a small group.
""")

code("""
# Visualise the clusters in the two most meaningful dimensions
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

sns.scatterplot(data=df, x="TotalPages", y="TotalDuration", hue="SegmentName",
                alpha=0.5, s=12, ax=axes[0])
axes[0].set_ylim(0, 4000)
axes[0].set_title("Segments: total pages vs total duration")
axes[0].set_xlabel("Total pages visited")
axes[0].set_ylabel("Total time on pages (seconds)")

sns.scatterplot(data=df, x="BounceRates", y="PageValues", hue="SegmentName",
                alpha=0.5, s=12, ax=axes[1])
axes[1].set_ylim(0, 120)
axes[1].set_title("Segments: bounce rate vs page value")
axes[1].set_xlabel("Bounce rate")
axes[1].set_ylabel("PageValues")
axes[1].legend(fontsize=7, loc="upper left")
save_chart("22_cluster_scatter")
""")

code("""
# Behavioural comparison across the most useful features
comparison_cols = ["TotalPages", "TotalDuration", "BounceRates", "ExitRates", "PageValues"]
melted = df.groupby("SegmentName")[comparison_cols].mean().reset_index().melt(
    id_vars="SegmentName", var_name="feature", value_name="average")

g = sns.FacetGrid(melted, col="feature", sharey=False, col_wrap=3, height=3.2)
g.map_dataframe(sns.barplot, x="SegmentName", y="average", color="#5c6bc0")
for ax in g.axes.flat:
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    ax.set_xlabel("")
g.fig.suptitle("Average behaviour per segment", y=1.03)
save_chart("23_segment_behaviour_comparison")
""")

md("""
**Interpretation.** The scatter plots show where segments overlap on selected
features. The facet bars compare the average behaviours used to describe them.
""")

code("""
# Consistency check: the saved pipeline must assign the same labels again
sample_sessions = cluster_data_test.head(5)
checked = cluster_pipeline.predict(sample_sessions)
print("Assignments for 5 unseen sessions:", checked)
print("Cluster centres (scaled space):", cluster_pipeline.named_steps["kmeans"].cluster_centers_.round(2))
""")

# ---------------------------------------------------------------------------
# Section 13 - Business insights
# ---------------------------------------------------------------------------
md("""
## Section 13 - Business insights

The next cell builds each insight **from the actual numbers in this run**:
finding, supporting evidence, business interpretation and suggested action.
Nothing is hard-coded from assumptions, and the same text is saved to
`reports/project_insights.json` for the AI assistant.
""")

code("""
insights = []

# --- Insight 1: PageValues is the strongest predictor -----------------------
top1 = importance_table.iloc[0]
insights.append({
    "id": 1,
    "finding": f"{top1['feature']} is the most important predictor of a purchase.",
    "evidence": (f"Random Forest importance = {top1['importance']:.3f} "
                 f"(next: {importance_table.iloc[1]['feature']} = "
                 f"{importance_table.iloc[1]['importance']:.3f}). "
                 f"Mean PageValues: {df.loc[df.Revenue, 'PageValues'].mean():.2f} for buyers vs "
                 f"{df.loc[~df.Revenue, 'PageValues'].mean():.2f} for non-buyers."),
    "interpretation": ("PageValues is associated with historical conversion. Its upstream "
                       "transaction-based calculation and timing are unverified."),
    "action": ("Audit when PageValues becomes available and how it was calculated. "
               "Use the diagnostic without PageValues as a starting point for early-session work."),
})

# --- Insight 2: Best segment conversion ------------------------------------
best_segment = cluster_profile.sort_values("PurchaseRate_%", ascending=False).iloc[0]
insights.append({
    "id": 2,
    "finding": (f"The segment '{best_segment['SegmentName']}' has the highest observed "
                f"purchase rate ({best_segment['PurchaseRate_%']:.1f}%)."),
    "evidence": (f"It holds {int(best_segment['Sessions'])} sessions "
                 f"({best_segment['Share_%']:.1f}% of all sessions), with mean PageValues "
                 f"{best_segment['PageValues']:.2f} and mean total duration "
                 f"{best_segment['TotalDuration']:.0f} seconds."),
    "interpretation": ("A small group of visitors browses far more pages and spends much more time "
                       "than average; they convert far above the overall rate."),
    "action": ("Review checkout friction for this group. Test targeted loyalty messages "
               "with a control group before spending broadly."),
})

# --- Insight 3: Lowest-converting segment ----------------------------------
worst_segment = cluster_profile.sort_values("PurchaseRate_%").iloc[0]
insights.append({
    "id": 3,
    "finding": (f"The segment '{worst_segment['SegmentName']}' has the lowest purchase rate "
                f"({worst_segment['PurchaseRate_%']:.1f}%) and "
                f"{worst_segment['Share_%']:.1f}% of all sessions."),
    "evidence": (f"Mean bounce rate {worst_segment['BounceRates']:.4f}, mean pages "
                 f"{worst_segment['TotalPages']:.1f}, mean duration "
                 f"{worst_segment['TotalDuration']:.0f} s, mean PageValues "
                 f"{worst_segment['PageValues']:.2f}."),
    "interpretation": ("This group leaves the site after only a few pages and rarely purchases "
                       "in the observed dataset."),
    "action": ("Inspect common entry pages for speed or relevance problems. Test a small "
               "landing-page improvement with a control group."),
})

# --- Insight 4: Month / seasonality ---------------------------------------
best_month = purchase_rate("Month").iloc[0]
insights.append({
    "id": 4,
    "finding": (f"{best_month.name} has the highest purchase rate "
                f"({best_month['PurchaseRate']:.1f}%), far above the overall "
                f"{y.mean() * 100:.1f}%."),
    "evidence": (f"{int(best_month['Sessions'])} sessions in {best_month.name}; programme "
                 "and stock should be ready before this period."),
    "interpretation": ("Conversion varies by month in these data. Campaigns, traffic mix and "
                       "seasonal demand could all contribute."),
    "action": ("Check if the strongest months repeat in newer data before adjusting stock "
               "or staffing."),
})

# --- Insight 5: Visitor type ----------------------------------------------
visitor_table = purchase_rate("VisitorType")
new_visitor = visitor_table.loc["New_Visitor"]
returning_rate = visitor_table.loc["Returning_Visitor", "PurchaseRate"]
insights.append({
    "id": 5,
    "finding": (f"New visitors convert at {new_visitor['PurchaseRate']:.1f}%, "
                f"against {returning_rate:.1f}% for returning visitors."),
    "evidence": (f"New visitors: {int(new_visitor['Sessions'])} sessions; returning visitors: "
                 f"{int(visitor_table.loc['Returning_Visitor', 'Sessions'])} sessions."),
    "interpretation": ("The visitor category is associated with conversion in this sample."),
    "action": ("For returning visitors show a concrete reason to finish the purchase "
               "(saved cart reminder, free-shipping threshold); for new visitors keep the "
               "first-session journey short and clear."),
})

# --- Insight 6: Model value of the best classifier ------------------------
insights.append({
    "id": 6,
    "finding": (f"The tuned Random Forest finds {tuned_metrics['Recall'] * 100:.1f}% of real "
                f"buyers with {tuned_metrics['Precision'] * 100:.1f}% precision "
                f"(PR-AUC {tuned_metrics['PR_AUC']:.3f})."),
    "evidence": (f"Test set: {len(y_test)} sessions, {int(y_test.sum())} purchases. "
                 f"Baseline PR-AUC = purchase rate = {y_test.mean():.3f}."),
    "interpretation": ("The model is far better than chance at ranking buyers, but it still "
                       "flags many non-buyers. It supports targeting, not decision automation."),
    "action": ("In a later, time-stamped evaluation, check calibration and precision at the "
               "contact budget before using scores for prioritisation."),
})

for insight in insights:
    print(f"INSIGHT {insight['id']}: {insight['finding']}")
    print("  Evidence:", insight["evidence"])
    print("  Meaning :", insight["interpretation"])
    print("  Action  :", insight["action"])
    print()
""")

md("""
**How to read these insights.** Every number above comes from this run. They are
*associations and model outputs*, not causal claims: raising PageValues in the
model does not force a real customer to buy. The What-If simulator in the app
shows exactly this difference between a prediction change and a real-world
effect.
""")

# ---------------------------------------------------------------------------
# Section 14 - Limitations
# ---------------------------------------------------------------------------
md("""
## Section 14 - Limitations and future work

### Real limitations of this project

1. **No customer identifiers.** Each row is one session, and UCI sampled one
   session per user. The file cannot support analysis of purchases across visits.
2. **One year, one shop.** The data comes from one online store over one year
   (no January, no April). The purchase rates and the model may not transfer to
   other shops, seasons or markets.
3. **Anonymous category codes.** OperatingSystems, Browser, Region and
   TrafficType are codes without names, so the business cannot act on them until
   they are mapped.
4. **Feature timing is unverified for live use.** Counts and durations describe
   the completed session. PageValues is transaction-associated, and the CSV
   provides no calculation window to rule out outcome-related information.
   Treat these as retrospective session-level results.
5. **Class imbalance and weak segments.** Only 15.6% of sessions convert, and the
   silhouette scores of the clusters are low: behaviour groups overlap a lot.
6. **No causal evidence.** Importance and purchase rates are associations.

### Future improvements (impact and feasibility)

| Priority | Improvement | Why needed | How to implement | Expected benefit | How to test it |
|---|---|---|---|---|---|
| 1 (high) | Session-level to user-level data | Removes the "buy tomorrow" mislabeling | Join sessions by user ID over time, build 30-day purchase labels | More realistic target, better recall | Compare PR-AUC with session vs user labels |
| 2 (high) | Early-session features | Live feature availability is unverified | Use the first 60 s / 5 pages and omit PageValues unless its timing is verified | Supports earlier scoring | Compare on a later, time-stamped holdout |
| 3 (medium) | Probability calibration | Probabilities may be over/under-confident | `CalibratedClassifierCV` around the final model, check calibration curve | Trustworthy probabilities for budget rules | Brier score and calibration plot |
| 4 (medium) | Economic threshold tuning | F1 omits business costs | Set a threshold using validation costs and margins | Aligns model with money | Profit curve on a later holdout |
| 5 (low/medium) | Segment-specific models | One model may hide group differences | Train a model per segment or add the segment as a feature | Better fit per behaviour group | Per-segment PR-AUC comparison |
| 6 (low) | Category name mapping | Codes are unreadable for business | Replace codes with real names from the shop's analytics | Actionable channel reporting | Re-run EDA with names and compare findings |

Priorities come from impact (how much the business result can change) and
feasibility (data we can realistically get).
""")

# ---------------------------------------------------------------------------
# Section 15 - Save
# ---------------------------------------------------------------------------
md("""
## Section 15 - Save models and results

Saved files (used by the Streamlit app):

| File | Content |
|---|---|
| `models/best_purchase_model.joblib` | tuned Random Forest pipeline (preprocessing + model) |
| `models/clustering_model.joblib` | scaler + K-Means pipeline |
| `models/model_metadata.json` | metrics, confusion matrices, curve points, feature importance, defaults |
| `reports/assistant_context.json` | compact evidence for the AI assistant |
| `reports/project_insights.json` | business insights |
| `reports/cluster_profiles.csv` | segment profiles |
| `reports/feature_importance.csv` | full importance table |
| `reports/model_comparison.csv` | model comparison table |

The app must use the **same** pipelines, so preprocessing cannot drift between
training and deployment.
""")

code("""
# Small helper so numpy types become normal JSON types
def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
""")

code("""
# Save both pipelines
joblib.dump(tuned_model, MODEL_DIR / "best_purchase_model.joblib")
joblib.dump(cluster_pipeline, MODEL_DIR / "clustering_model.joblib")
print("Saved models:", sorted(path.name for path in MODEL_DIR.glob("*.joblib")))
""")

code("""
# Curve points for the app (downsampled so the JSON stays small)
def curve_points(y_true, probabilities, max_points=60):
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    step_roc = max(1, len(fpr) // max_points)
    step_pr = max(1, len(precision) // max_points)
    return {
        "roc": [{"fpr": round(float(a), 4), "tpr": round(float(b), 4)}
                for a, b in zip(fpr[::step_roc], tpr[::step_roc])],
        "pr": [{"recall": round(float(a), 4), "precision": round(float(b), 4)}
               for a, b in zip(recall[::step_pr], precision[::step_pr])],
    }

all_model_details = {}
for name, model in fitted_models.items():
    probabilities = model.predict_proba(X_test)[:, 1]
    all_model_details[name] = {
        "metrics": evaluate_model(model, X_test, y_test, name),
        "confusion_matrix": confusion_matrix(y_test, model.predict(X_test)).tolist(),
        "curves": curve_points(y_test, probabilities),
    }

tuned_probabilities = tuned_model.predict_proba(X_test)[:, 1]
all_model_details["Random Forest (tuned)"] = {
    "metrics": tuned_metrics,
    "confusion_matrix": confusion_matrix(y_test, tuned_model.predict(X_test)).tolist(),
    "curves": curve_points(y_test, tuned_probabilities),
}

print("Details prepared for:", list(all_model_details))
""")

code("""
# Input defaults for the app: typical (median / most frequent) training session
defaults = {}
for col in numeric_features:
    defaults[col] = float(X_train[col].median())
for col in categorical_features:
    mode_value = X_train[col].mode()[0]
    defaults[col] = str(mode_value) if col == "Weekend" else int(mode_value) if col in (
        "OperatingSystems", "Browser", "Region", "TrafficType") else str(mode_value)

# Allowed values for the categorical inputs
allowed_values = {
    "Month": [m for m in MONTH_ORDER if m in df["Month"].unique()],
    "VisitorType": sorted(df["VisitorType"].unique().tolist()),
    "Weekend": ["Weekday", "Weekend"],
    "OperatingSystems": sorted(int(v) for v in df["OperatingSystems"].unique()),
    "Browser": sorted(int(v) for v in df["Browser"].unique()),
    "Region": sorted(int(v) for v in df["Region"].unique()),
    "TrafficType": sorted(int(v) for v in df["TrafficType"].unique()),
}

# Ranges for sliders in the app
input_ranges = {}
for col in numeric_features:
    input_ranges[col] = {
        "min": float(np.floor(df[col].min())),
        "max": float(np.ceil(df[col].quantile(0.99))),
        "median": float(df[col].median()),
    }

print("Defaults:", defaults)
""")

code("""
metadata = {
    "project": {
        "title": "E-Commerce Purchase Prediction & Behavior Mining",
        "course": "Data Mining - AIE323",
        "dataset": "UCI Online Shoppers Purchasing Intention Dataset",
        "random_state": RANDOM_STATE,
    },
    "dataset_summary": {
        "raw_rows": raw_rows,
        "rows_after_cleaning": int(len(df)),
        "columns": raw_columns,
        "columns_after_feature_engineering": X.shape[1] + 1,
        "duplicates_removed": duplicates_removed,
        "missing_values": missing_values,
        "purchases": int(df["Revenue"].sum()),
        "purchase_rate": round(float(df["Revenue"].mean()), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_purchase_rate": round(float(y_test.mean()), 4),
    },
    "features": {
        "numeric": numeric_features,
        "categorical": categorical_features,
        "engineered": ["TotalPages", "TotalDuration", "AvgDurationPerPage"],
    },
    "models": all_model_details,
    "training_cv": training_cv,
    "final_model": {
        "name": "Random Forest (tuned)",
        "params": grid_search.best_params_,
        "cv_f1": round(float(grid_search.best_score_), 4),
        "test_metrics": tuned_metrics,
    },
    "feature_importance": importance_table.head(25).to_dict(orient="records"),
    "permutation_importance": perm_table.to_dict(orient="records"),
    "feature_selection": {
        "k": k_best,
        "cv_f1": {"full": round(float(grid_search.best_score_), 4),
                  "selected": round(selected_cv_f1, 4)},
        "selected_features": selected_features,
        "comparison": [full_metrics, selected_metrics],
    },
    "page_values_diagnostic": timing_diagnostic,
    "clustering": {
        "k": int(best_k),
        "silhouette_scores": {str(k): round(float(s), 4) for k, s in zip(k_values, silhouettes)},
        "chosen_silhouette": round(float(chosen_silhouette), 4),
        "segments": [
            {
                "cluster": int(cluster),
                "name": cluster_names[cluster],
                "sessions": int(row["Sessions"]),
                "share_pct": float(row["Share_%"]),
                "purchase_rate_pct": float(row["PurchaseRate_%"]),
                "avg_pages": float(row["TotalPages"]),
                "avg_duration": float(row["TotalDuration"]),
                "avg_bounce": float(row["BounceRates"]),
                "avg_exit": float(row["ExitRates"]),
                "avg_page_values": float(row["PageValues"]),
            }
            for cluster, row in cluster_profile.iterrows()
        ],
        "features_used": cluster_features,
        "target_used_in_clustering": False,
    },
    "insights": insights,
    "input_defaults": defaults,
    "input_ranges": input_ranges,
    "allowed_values": allowed_values,
    "evaluation_note": (
        "All metrics are computed on the untouched 20% test set with the preprocessing "
        "fitted inside the pipeline on the training data only. Random Forest parameters "
        "were selected by training cross-validation F1. Scores describe recorded sessions."
    ),
}

with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(clean_json(metadata), f, indent=2, ensure_ascii=False)

print("Saved: models/model_metadata.json")
""")

code("""
# Business insights, cluster profiles, importance and comparison tables as files
with open(REPORT_DIR / "project_insights.json", "w", encoding="utf-8") as f:
    json.dump(clean_json(insights), f, indent=2, ensure_ascii=False)

cluster_output = cluster_profile.copy()
cluster_output["SegmentName"] = [cluster_names[c] for c in cluster_output.index]
cluster_output.to_csv(REPORT_DIR / "cluster_profiles.csv")

importance_table.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

comparison_with_tuned = pd.concat([comparison, pd.DataFrame([tuned_metrics])],
                                  ignore_index=True).drop_duplicates(subset="Model", keep="last")
comparison_with_tuned.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

pd.DataFrame([full_metrics, selected_metrics]).to_csv(
    REPORT_DIR / "feature_selection_comparison.csv", index=False)

print(sorted(p.name for p in REPORT_DIR.glob("*.*")))
print("Figures:", len(list(FIG_DIR.glob("*.png"))))
""")

code("""
# Compact evidence file for the AI assistant (real results only, small size)
assistant_context = {
    "how_to_use": (
        "Answer questions about this data mining project using ONLY this evidence. "
        "Never invent statistics, model results, dataset facts or segments. "
        "If the evidence does not contain the answer, say so. Distinguish observed data "
        "from model predictions. Predictions do not prove causation. Quantify where possible "
        "and keep answers short and clear."
    ),
    "project": metadata["project"],
    "dataset": metadata["dataset_summary"],
    "attributes": {
        "numeric": numeric_features,
        "categorical": categorical_features,
        "note": "Month has 10 values, no January and no April. OS/Browser/Region/TrafficType are anonymous codes.",
    },
    "eda_findings": {
        "purchase_rate_pct": round(float(df["Revenue"].mean() * 100), 2),
        "purchase_rate_by_month_pct": {k: float(v) for k, v in (purchase_rate("Month")["PurchaseRate"]).items()},
        "purchase_rate_by_visitor_type_pct": {k: float(v) for k, v in (purchase_rate("VisitorType")["PurchaseRate"]).items()},
        "purchase_rate_weekend_pct": {k: float(v) for k, v in (purchase_rate("Weekend")["PurchaseRate"]).items()},
        "purchase_rate_top_traffic_types_pct": {
            str(k): float(v) for k, v in purchase_rate("TrafficType").loc[
                df["TrafficType"].value_counts().head(10).index, "PurchaseRate"].items()
        },
        "mean_pages_by_outcome": {
            outcome: {col: round(float(val), 2)
                      for col, val in df.groupby("Revenue")[
                          ["Administrative", "Informational", "ProductRelated"]].mean().loc[outcome].items()}
            for outcome in [False, True]
        },
        "mean_session_values_by_outcome": {
            str(outcome): {
                "PageValues": round(float(group["PageValues"].mean()), 2),
                "BounceRates": round(float(group["BounceRates"].mean()), 4),
                "ExitRates": round(float(group["ExitRates"].mean()), 4),
                "TotalDuration_seconds": round(float(group["TotalDuration"].mean()), 1),
            }
            for outcome, group in df.groupby("Revenue")
        },
    },
    "models": {
        name: details["metrics"] for name, details in all_model_details.items()
    },
    "final_model": {
        "name": "Random Forest (tuned)",
        "chosen_because": "Tuned Random Forest experiment selected parameters by stratified training-CV F1.",
        "hyperparameters": grid_search.best_params_,
        "cv_f1": round(float(grid_search.best_score_), 4),
        "test_metrics": tuned_metrics,
        "confusion_matrix_test": all_model_details["Random Forest (tuned)"]["confusion_matrix"],
        "confusion_matrix_note": "rows = actual (no purchase, purchase), columns = predicted",
    },
    "top_features": [
        {"feature": row["feature"], "importance": round(float(row["importance"]), 4)}
        for _, row in importance_table.head(10).iterrows()
    ],
    "permutation_importance_top": [
        {"feature": row["feature"], "f1_drop": round(float(row["importance"]), 4)}
        for _, row in perm_table.head(5).iterrows()
    ],
    "feature_selection": metadata["feature_selection"],
    "page_values_diagnostic": metadata["page_values_diagnostic"],
    "clustering": metadata["clustering"],
    "business_insights": insights,
    "what_if_note": (
        "The What-If simulator changes inputs and re-runs the trained model. This shows how the "
        "MODEL output moves, not how a real customer would behave."
    ),
    "limitations": [
        "Session-level data only: the same person cannot be followed across visits.",
        "One shop, one year, no January and no April data.",
        "OperatingSystems, Browser, Region and TrafficType are anonymous codes.",
        "Final durations and counts describe completed sessions. The timing and outcome "
        "provenance of transaction-associated PageValues are unverified for live use.",
        "Clusters overlap (low silhouette scores); they are descriptive, not definitive.",
        "All findings are associations, not causal effects.",
    ],
}

with open(REPORT_DIR / "assistant_context.json", "w", encoding="utf-8") as f:
    json.dump(clean_json(assistant_context), f, indent=2, ensure_ascii=False)

size_kb = (REPORT_DIR / "assistant_context.json").stat().st_size / 1024
print(f"Saved assistant_context.json ({size_kb:.1f} KB)")
""")

code("""
# Final check: reload the saved models and predict (same preprocessing as training)
loaded_model = joblib.load(MODEL_DIR / "best_purchase_model.joblib")
loaded_cluster = joblib.load(MODEL_DIR / "clustering_model.joblib")

demo_session = X_test.iloc[[0]].copy()
print("Demo session purchase probability: {:.3f}".format(
    loaded_model.predict_proba(demo_session)[0, 1]))
print("Demo session segment:", cluster_names[int(loaded_cluster.predict(cluster_data_test.iloc[[0]])[0])])
print("Reload OK. Files in models/:", sorted(p.name for p in MODEL_DIR.glob("*")))
""")

md("""
**Interpretation.** The saved pipelines reload and predict without help from any
notebook variable. Because the whole preprocessing block travels inside the
pipeline, the Streamlit app gets exactly the same transformations that were
fitted here on the training data.

**Project done.** Next: open `app/app.py` and run
`streamlit run app/app.py` to use the models interactively.
""")

# ---------------------------------------------------------------------------
# Build the notebook
# ---------------------------------------------------------------------------
nb = nbf.v4.new_notebook(cells=cells)
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(NB_PATH))
print(f"Notebook written: {NB_PATH} ({len(cells)} cells)")
