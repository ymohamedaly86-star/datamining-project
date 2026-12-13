# 3–5 Minute Demonstration Script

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

> We studied 12,205 cleaned shopping sessions from the UCI dataset. We want to estimate whether a session ends in a purchase and discover groups with similar browsing behavior. The original file has 17 predictors and a purchase label. About 15.6% of the cleaned sessions resulted in a purchase.

## 0:35–1:10 | Findings and model

Open **Data Insights**, then **Model Performance**. Point to the PageValues chart
and the holdout F1 and PR-AUC.

> Buyers tend to have higher PageValues. The majority-class baseline gets 84.4% accuracy by predicting no purchases, so we track buyer recall and precision. We compared Logistic Regression, a Decision Tree and a Random Forest. We used training-only cross-validation and evaluated the tuned Random Forest on a separate test set. Its test F1 is 0.680 and its average precision is 0.720.

## 1:10–1:45 | Purchase prediction

Open **Purchase Prediction**. Leave the example values in place and click the
prediction button. Point to the probability and resulting purchase classification.

> The form builds the derived session fields and passes them through the saved preprocessing and model. The default session scores 7.0%.

## 1:45–2:15 | Visitor segmentation

In **Visitor Segmentation**, click **Assign segment** with the default values.
Point out the returned segment and compare the observed conversion rates.

> K-Means groups similar sessions using scaled browsing features. For this run we use 3 clusters. The highest observed purchase rate is 29.8% for Heavy Explorers. We calculated purchase rates after assigning the clusters.

## 2:15–3:20 | AI Assistant

Open **AI Assistant** and click the three suggested questions in turn. Allow
about 15 seconds per question. Use the answer key if needed.

1. **Which features are most important for predicting purchases?** Look for PageValues and its forest importance of 0.364.
2. **Which visitor segment has the highest observed purchase rate?** Look for Heavy Explorers at 29.8%.
3. **How does the best classification model perform on the test set?** Check its F1 of 0.6801 and average precision of 0.7204.

> The assistant sends an aggregate evidence file with our question. The metrics on screen can be checked against the notebook.

## 3:20–4:20 | Three What-If scenarios

Open **What-If Simulator**. Select each preset and point to the original bar,
modified bar and percentage-point change.

1. **Deep browsing** changes product pages to 200 and product-page time to 8,000 seconds. The estimate moves from 7.0% to 11.7%.
2. **Higher PageValues** sets PageValues to 60. The estimate moves from 7.0% to 76.5%.
3. **New visitor on a weekend** changes the visitor category and day type. The estimate moves from 7.0% to 13.8%.

> Each pair comes from the same trained model. These predictions do not establish causation.

## 4:20–4:45 | Limitations and next step

> Our results come from one site's historical sessions. Some inputs may be available only late in a session. We'd test a model using only early, pre-purchase signals, and compare calibration and average precision on a later cohort.

## Potential instructor questions

- **Why these algorithms?** The dummy model shows what majority guessing achieves. Logistic Regression, a Decision Tree and a Random Forest let us compare linear, nonlinear and ensemble approaches.
- **Why Logistic Regression?** It is a useful linear reference with interpretable coefficients and a compact fit on scaled and encoded inputs.
- **Why Random Forest?** Averaging many trees can model nonlinear feature interactions and reduce the instability of a single tree. We tune using training-fold F1.
- **What is class imbalance?** The purchase class accounts for only 15.6% of cleaned sessions. A model can get high accuracy by missing almost all buyers.
- **Why ROC-AUC and PR-AUC?** ROC-AUC measures ranking across positive and negative cases. PR-AUC, reported as average precision, summarizes the precision and recall tradeoff for the rarer buyer class.
- **What is data leakage?** Leakage occurs when training uses information unavailable at prediction time or information from held-out examples. We split before learned preprocessing, use training-only cross-validation, and document the timing caveat for PageValues.
- **Why K-Means?** Its centers give reproducible profiles for continuous browsing data. Scaling keeps duration units from dominating the distance calculation.
- **How were clusters selected?** We evaluated standardized features for k from 2 through 8 with inertia and silhouette, chose k = 3, and named segments by their measured behavior. `Revenue` is used afterward to describe conversion.
- **What does feature importance mean?** It describes influence on the fitted model. The forest's split-based ranking is cross-checked by measuring the change in F1 when an input is shuffled.
- **How does the AI assistant access evidence?** The app includes the notebook's aggregate JSON in the OpenRouter request, with instructions to use those facts and report gaps. Compare figures with the local answer key.
- **How does the What-If tool work?** It applies changed controls to a copy of the baseline, recalculates the derived inputs for both sessions, then runs the same saved pipeline on each. The chart shows probability and the percentage-point difference.
- **What are the limitations?** One historical site limits generalization. Feature timing constrains early predictions, the scores have not been calibrated, and cluster conversion rates are descriptive. We would validate on a later cohort and test any intervention experimentally.
