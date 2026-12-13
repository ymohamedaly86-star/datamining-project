# Acceptance Checklist

**E-Commerce Purchase Prediction & Behavior Mining** · AIE323 Data Mining

PASS means the item was checked against this release. FAIL identifies a test
that exposed an unresolved issue. NOT TESTED identifies an external step that
requires an authorized deployment.

| Requirement | Status | Verification |
| --- | --- | --- |
| Original dataset available and valid | PASS | Packaged CSV matched the official UCI download byte for byte. |
| Dataset understanding | PASS | Notebook and report document the source, attributes, target, dimensions, and class balance. |
| At least 10 EDA visualizations | PASS | Notebook produced 14 EDA and data-preparation figures. |
| Written EDA interpretations | PASS | Notebook contains interpretations paired with the exploratory figures. |
| Missing values and duplicates handled | PASS | Zero missing entries and 125 exact duplicates removed. Pipeline includes imputers. |
| Outlier analysis | PASS | IQR summary and boxplot document the decision to retain plausible extremes. |
| Data preprocessing | PASS | Saved preprocessing was checked against the training rows. |
| Leakage prevention | PASS | Used stratified holdout, training folds for selection and tuning, and pipeline-based preprocessing and feature selection. The report documents the feature timing limitation for PageValues. |
| Feature engineering | PASS | Notebook and app derive the same three per-session features. |
| At least 3 classification algorithms | PASS | Logistic Regression, Decision Tree, and Random Forest trained and evaluated. |
| Baseline model | PASS | Majority-class DummyClassifier trained and evaluated. |
| All required evaluation metrics | PASS | Accuracy, precision, recall, F1, ROC-AUC, and average precision independently reproduced from holdout predictions. |
| Hyperparameter tuning | PASS | Training-only three-fold stratified grid search with F1 scoring. |
| Feature importance | PASS | Split-based and permutation importances exported and documented. |
| Feature selection comparison | PASS | Full and SelectKBest pipelines compared with training CV and holdout scores. |
| K-Means segmentation | PASS | Compared k from 2 through 8 using scaled behavior and excluded Revenue from fit inputs. |
| Cluster analysis and interpretation | PASS | Reproduced cluster assignments, sizes, and observed conversion rates from disk. |
| At least 5 actionable insights | PASS | Six evidence-based actions in the notebook, app, and report. |
| Limitations and Future Work | PASS | Dedicated report and notebook sections describe limitations and concrete follow-up experiments. |
| Saved classification model | PASS | Loaded the saved pipeline and reproduced probabilities and holdout scores. |
| Saved clustering model | PASS | Loaded the saved pipeline and reproduced session assignments and profile counts. |
| JSON evidence files | PASS | Parsed and checked metadata, assistant context, and business insights against notebook results. |
| Complete and executable notebook | PASS | Executed all 68 code cells from a fresh Python 3.11 kernel with zero errors or stderr. Verified 23 notebook chart outputs and corresponding PNGs. |
| Seven Streamlit tabs | PASS | All seven tabs loaded in AppTest and a local Chromium browser. |
| Working real-model predictions | PASS | Browser prediction and automated model checks used the saved classification pipeline. |
| Working visitor segmentation | PASS | Assigned a session in the browser and checked cluster assignments independently. |
| AI assistant integration | PASS | Verified credential configuration, grounded request construction, and nine mocked failure paths. The supplied key authenticated successfully. |
| Three verified AI questions | PASS | With `openrouter/free` set for the validation process, live answers matched PageValues as the leading feature, Heavy Explorers as the highest-converting segment, and the tuned Random Forest’s six held-out metrics and confusion matrix. |
| Working What-If simulator | PASS | Browser and AppTest confirmed control changes and model-backed probability comparisons. |
| Three verified What-If scenarios | PASS | Verified all four presets and the displayed deltas against the saved pipeline. |
| README.md | PASS | Reviewed instructions against the project structure, runtime, measured results, and Streamlit deployment documentation. |
| requirements.txt | PASS | Installed in a clean Python 3.11 environment and ran `pip check`. |
| .env.example | PASS | Verified both placeholders and app handling for local placeholders and Cloud secrets. |
| .gitignore | PASS | Tested exclusions with `git check-ignore` and verified essential artifacts stay eligible for tracking. |
| PDF report | PASS | Generated `final_project_report.pdf` with the 18 requested topics and actual project figures and results. |
| PDF report inspected | PASS | Opened and rendered every page, checked for blank pages and clipped content, and reviewed charts and tables. |
| Demo script | PASS | Contains a 4:45 walkthrough, three AI questions, three What-If presets, and instructor Q&A. |
| Local application tested | PASS | Launched a real Streamlit server and exercised the packaged app through Chromium and AppTest. |
| Deployment readiness | PASS | Clean Windows install, Linux wheel resolution for Python 3.11, reliable paths, model assets, secret exclusions, and documented Community Cloud settings verified. |
| Final project structure verified | PASS | Verified the submission ZIP, expected assets and reports, and load paths after unpacking. |
| Supplied batch model in interactive chat | FAIL | The locally configured `openai/gpt-6.3-astra:batch` returned HTTP 404 on Chat Completions. The live deployment uses `openrouter/free`. The non-batch Astra route returned HTTP 402 during local verification. |
| Public Cloud deployment and URL | PASS | Verified unauthenticated HTTP access and app health. The [public app](https://datamining-project-youssef.streamlit.app/) reproduced a 7.0% baseline prediction, assigned Average Browsers, and showed the What-If increase to 76.5%. |
| OpenRouter on Streamlit Cloud | PASS | Configured private Streamlit secrets and verified a live `openrouter/free` response. It identified PageValues as the top predictor at 0.364, matching the exported evidence. An earlier request returned an empty response and was handled by the app. |
