# AI Assistant Demo Questions and Answer Key

The answer key below comes from `reports/assistant_context.json`,
`models/model_metadata.json`, and the executed notebook. The three questions
were checked against local evidence and used in request tests. Live answers
require an OpenRouter key and an available model.

---

## Question 1: Which features are most important for predicting purchases?

**Reference answer (from `models/model_metadata.json`):**

The strongest feature is **PageValues** with a Random Forest
importance of **0.364**, far above the next one
(ExitRates, 0.076). Permutation
importance on the test set agrees: shuffling PageValues drops F1 by
0.45.

Top five features:

| Rank | Feature | Importance |
|---|---|---|
| 1 | PageValues | 0.364 |
| 2 | ExitRates | 0.076 |
| 3 | TotalDuration | 0.060 |
| 4 | ProductRelated_Duration | 0.057 |
| 5 | TotalPages | 0.045 |

PageValues is a transaction-derived page-value statistic. Feature importance
describes the fitted model's reliance on an input. Prospective use requires
checking that the statistic is available before the prediction time.

---

## Question 2: Which visitor segment has the highest observed purchase rate?

**Reference answer (from the clustering results):**

The segment **"Heavy Explorers"** has the highest observed purchase rate:
**29.8%** on 1,324 sessions
(10.8% of all sessions), far above the overall
15.6%. Its sessions average 127 pages and
5191 seconds of browsing.

For contrast, the lowest segment, "Quick Bouncers (low engagement)", converts at
0.6%.

The cluster pipeline uses behavioral inputs. The purchase rate describes the
sessions in each fitted segment after assignment.

---

## Question 3: How does the best classification model perform on the test set?

**Reference answer for 2,441 holdout sessions**

The deployed model is the **Random Forest (tuned)**. On the untouched test set:

| Metric | Value |
|---|---|
| Accuracy | 0.8959 |
| Precision | 0.6553 |
| Recall | 0.7068 |
| F1 | 0.6801 |
| ROC-AUC | 0.9273 |
| PR-AUC | 0.7204 |

The confusion matrix contains 1,917 true negatives, 142 false
positives, 112 false negatives and 270 true positives.

About 89.6% accuracy looks high, but a model that
always says "no purchase" already gets 84.4%.
The real gains are in recall (0.71) and PR-AUC
(0.720, against a 0.157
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
