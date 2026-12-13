# E-Commerce Purchase Prediction & Behavior Mining

**Course** · Data Mining (AIE323)

[Open the live Streamlit app](https://datamining-project-youssef.streamlit.app/)

This project predicts whether an online shopping session ends in a purchase,
compares classification approaches, and describes visitor behavior with K-Means.
The Streamlit app serves the trained pipelines and lets users inspect the
evidence, compare What-If predictions, and ask questions through OpenRouter.

## Dataset

The UCI Online Shoppers Purchasing Intention Dataset records 12,330 sessions
with 17 predictors and the Boolean target `Revenue`. Predictors describe page
counts and time by page type, bounce and exit rates, PageValues, month, visitor
type, weekend, and browser, system, region, and traffic categories. The notebook
found no missing values and removed 125 exact duplicates, leaving 12,205
sessions and 1,908 purchases (15.6%). The bundled CSV matches the UCI download.

Sakar, C., & Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q).
UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Methodology and results

1. Profile the data and interpret 14 exploratory charts, including the outlier
   analysis. Review extreme sessions and keep them as plausible observations.
2. Derive `TotalPages`, `TotalDuration`, and `AvgDurationPerPage` from each row.
3. Use an 80/20 stratified split with 9,764 training and 2,441 holdout sessions.
   Fit imputation, scaling, encoding, and supervised feature selection inside
   training pipelines and cross-validation folds.
4. Compare a majority-class dummy baseline, Logistic Regression, Decision Tree,
   and Random Forest. Use training cross-validation for model choices and tune
   the forest with a three-fold stratified grid search scored on buyer-class F1.
5. Evaluate accuracy, precision, recall, F1, ROC-AUC, and average precision
   (reported as PR-AUC). Inspect error counts, split and permutation importance,
   and the comparison between the full and SelectKBest feature sets.
6. Fit a standardization and K-Means pipeline on training-session behavior. Use
   inertia and silhouette to compare cluster counts. Calculate observed purchase
   rates after assignment using `Revenue` to describe each group.

### Holdout classification results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.8435 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1565 |
| Logistic Regression | 0.8472 | 0.5075 | 0.7958 | 0.6198 | 0.9096 | 0.6626 |
| Decision Tree | 0.8447 | 0.5023 | 0.8639 | 0.6352 | 0.9130 | 0.6725 |
| Random Forest | 0.9005 | 0.7683 | 0.5209 | 0.6209 | 0.9253 | 0.7277 |
| **Random Forest (tuned)** | **0.8959** | **0.6553** | **0.7068** | **0.6801** | **0.9273** | **0.7204** |

The saved model is the tuned Random Forest. At its operating threshold, it
identified 270 of 382 buyers and flagged 142 non-buyers. The baseline missed
every buyer. The 20-feature comparison achieved cross-validation F1 0.6842 and
holdout F1 0.6717. This small cross-validation difference did not trigger a change
to the declared full-feature model. PageValues ranks first in feature importance.
Refitting without PageValues yielded holdout F1 0.3558 and average precision
0.3717, illustrating how much the benchmark depends on that input.

### Visitor segmentation and business insights

The standardized training search selected **three clusters** with a sampled
silhouette of **0.4269**. The app assigns a new session using that same saved
scaling and K-Means pipeline.

| Segment | Sessions | Observed purchase rate |
| --- | ---: | ---: |
| Average Browsers | 9,951 | 15.2% |
| Heavy Explorers | 1,324 | 29.8% |
| Quick Bouncers (low engagement) | 930 | 0.6% |

See the [cluster profiles](reports/cluster_profiles.csv) for behavior averages.

- Audit when PageValues becomes available. Its strong association with purchase
  in the historical data makes a before-purchase feature timing check important.
- Compare checkout completion for the segment with the highest observed
  conversion. Use an experiment to test whether removing friction helps.
- Inspect entry pages for the quickest-to-exit group and test a low-cost landing
  page change before increasing paid retargeting.
- Review inventory and staffing ahead of November. It has the highest observed
  conversion rate in this data. Validate the pattern in a later season.
- Test different prompts for new and returning visitors. New visitor sessions
  convert more often in this dataset, which gives a basis for an experiment.
- Measure precision at a small outreach budget before using scores to prioritize
  contacts. The holdout results show the cost of false positives at the default threshold.

The [final report](reports/final_project_report.pdf) and [evidence JSON](reports/project_insights.json)
give the supporting figures.

## Install and run locally

Use Python 3.11. Run these commands from the extracted project root in Windows PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3.11 -m venv .venv`, then use `.venv/bin/python`
in place of `.\.venv\Scripts\python.exe` below.

### Notebook

```powershell
.\.venv\Scripts\python.exe -m notebook notebooks/Data_Mining_Final_Project.ipynb
```

In Jupyter, restart the kernel and run all cells. The notebook writes the models,
charts, and evidence. To execute it headlessly from a fresh kernel, run:

```powershell
.\.venv\Scripts\python.exe tools/execute_notebook.py
```

### Streamlit

The submission includes trained models and evidence. Launch from the
project root and open the local address printed by Streamlit.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

The seven tabs are Overview, Purchase Prediction, Visitor Segmentation, Data
Insights, Model Performance, What-If Simulator, and AI Assistant. The project
uses pandas, NumPy, scikit-learn, joblib, matplotlib, seaborn, Jupyter, Streamlit,
requests, and python-dotenv. The report generator uses headless Chromium.

Run `.\.venv\Scripts\python.exe tools/test_app.py` for model, tab, What-If,
and assistant request tests. After rerunning training, regenerate demo evidence
with `.\.venv\Scripts\python.exe tools/make_docs.py`, then rebuild the PDF with
`.\.venv\Scripts\python.exe tools/make_report.py` (Chrome or Edge required).

### AI Assistant

Copy `.env.example` to `.env` in the project root. Set `OPENROUTER_API_KEY`
and `OPENROUTER_MODEL` to a model available to your OpenRouter account. Restart
the app and open **AI Assistant**. Keep `.env` private. This tab uses OpenRouter's
Chat Completions API and needs a model that supports interactive chat. For
example, `openai/gpt-6.3-astra:batch` is an asynchronous batch route and returns
404 on Chat Completions. [Chat Completions documentation](https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion)

The three live demonstration questions were verified with `openrouter/free`.
To use it for a PowerShell session while keeping your saved `.env` settings,
set `$env:OPENROUTER_MODEL = 'openrouter/free'` before starting Streamlit.

The request includes `reports/assistant_context.json`, an aggregate summary of
notebook evidence, and instructions to use that evidence and acknowledge gaps.
The assistant handles missing credentials and API failures. The [answer key](docs/AI_ASSISTANT_DEMO.md)
lists three demonstration questions with local reference answers. Live answer
verification requires a valid key and model. [OpenRouter model catalog](https://openrouter.ai/models)

### What-If Simulator

Choose a preset or edit the session controls. The same saved purchase pipeline
scores the original and modified sessions. The tab displays both probabilities
and the percentage-point difference. The four presets cover deep browsing,
PageValues, a new weekend visitor, and lower bounce and exit rates.
Model predictions do not establish causation. [Verified scenarios](docs/WHAT_IF_SCENARIOS.md)

## Deploy on Streamlit Community Cloud

1. In [Streamlit Community Cloud](https://share.streamlit.io), choose **Create app**.
2. Select repository `ymohamedaly86-star/datamining-project`, branch `main`, and
   main file path `app/app.py`. [Project repository](https://github.com/ymohamedaly86-star/datamining-project)
3. In **Advanced settings**, choose **Python 3.11**. To enable the assistant,
   save the following top-level entries in **Secrets** using your own values.

   ```toml
   OPENROUTER_API_KEY = "PASTE_YOUR_OPENROUTER_API_KEY_HERE"
   OPENROUTER_MODEL = "openrouter/free"
   ```

4. Click **Deploy**, open the resulting `streamlit.app` URL, and test a purchase
   prediction, a segment assignment, a What-If preset, and an assistant question.
   Check public access in a signed-out window if public access is required.

Keep `.env` and `.streamlit/secrets.toml` out of Git. The app loads Cloud
credentials from private project settings. [Deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Cloud secrets documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## Limitations and future work

- A single store and historical period limit generalization. Evaluate the same
  pipeline on a later period and another store, reporting F1 and average precision.
- Several browsing signals are only available late in a session. Train a model
  on timestamped early-session features and compare average precision at fixed
  session checkpoints, including a model with PageValues excluded.
- The model scores have no prospective calibration check. Compare calibration
  curves and Brier score on later data before using them to set spending thresholds.
- The segmentation and What-If results are descriptive. Test proposed changes
  with randomized splits and measure conversion, margin, and contact cost.

## Project files

```text
Data Mining Project/
├── app/                   Streamlit application and model input helpers
├── data/                  Original UCI CSV used by the notebook
├── docs/                  AI answer key and What-If scenario results
├── models/                Saved pipelines and shared model metadata
├── notebooks/             Executed end-to-end notebook
├── reports/               PDF, demo script, checklist, charts, and evidence
├── tools/                 Notebook, app test, report, and demo helpers
├── .env.example           OpenRouter settings template
├── .gitignore             Secrets, caches, and local environment exclusions
├── requirements.txt       Tested Python dependencies
└── README.md
```

[Presentation script](reports/demo_script.md) · [Acceptance checklist](reports/acceptance_checklist.md)
