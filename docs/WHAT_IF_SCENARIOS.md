# What-If Scenarios (real model output)

These scenarios were produced by running the **saved** model
(`models/best_purchase_model.joblib`) on a baseline session and then on modified
sessions. The same numbers appear in the **What-If Simulator** tab when the
matching preset is selected.

The app's **baseline session** uses rounded training medians and most frequent
categories. Its purchase probability is **7.0%** and its segment
is **Average Browsers**. Differences use unrounded model estimates.

| Scenario | Original | Modified | Difference |
|---|---|---|---|
| Scenario 1 - Deep browsing (200 product pages, 8000 s) | 7.0% | 11.7% | +4.7 pp |
| Scenario 2 - Higher PageValues (0 -> 60) | 7.0% | 76.5% | +69.6 pp |
| Scenario 3 - New visitor on a weekend | 7.0% | 13.8% | +6.8 pp |
| Scenario 4 - Lower exit and bounce rates | 7.0% | 7.8% | +0.9 pp |

## Scenario 1 - Deep browsing (200 product pages, 8000 s)

A visitor looks at far more products and stays much longer on product pages.

| Feature | Original | Modified |
|---|---|---|
| ProductRelated | 18 | 200 |
| ProductRelated_Duration (s) | 617 | 8000 |
| PageValues | 0.0 | 0.0 |
| BounceRates | 0.003 | 0.003 |
| ExitRates | 0.025 | 0.025 |
| VisitorType | Returning_Visitor | Returning_Visitor |
| Weekend | Weekday | Weekday |
| TotalPages (derived) | 19 | 201 |

The modeled probability changes from **7.0%** to
**11.7%** (**+4.7 percentage points**).
The original segment is Average Browsers and the modified segment is Heavy Explorers.

## Scenario 2 - Higher PageValues (0 -> 60)

This tests the fitted model's sensitivity to its strongest reported feature.

| Feature | Original | Modified |
|---|---|---|
| ProductRelated | 18 | 18 |
| ProductRelated_Duration (s) | 617 | 617 |
| PageValues | 0.0 | 60.0 |
| BounceRates | 0.003 | 0.003 |
| ExitRates | 0.025 | 0.025 |
| VisitorType | Returning_Visitor | Returning_Visitor |
| Weekend | Weekday | Weekday |
| TotalPages (derived) | 19 | 19 |

The modeled probability changes from **7.0%** to
**76.5%** (**+69.6 percentage points**).
The original segment is Average Browsers and the modified segment is Average Browsers.

## Scenario 3 - New visitor on a weekend

This gives the same browsing activity a different visitor type and day context.

| Feature | Original | Modified |
|---|---|---|
| ProductRelated | 18 | 18 |
| ProductRelated_Duration (s) | 617 | 617 |
| PageValues | 0.0 | 0.0 |
| BounceRates | 0.003 | 0.003 |
| ExitRates | 0.025 | 0.025 |
| VisitorType | Returning_Visitor | New_Visitor |
| Weekend | Weekday | Weekend |
| TotalPages (derived) | 19 | 19 |

The modeled probability changes from **7.0%** to
**13.8%** (**+6.8 percentage points**).
The original segment is Average Browsers and the modified segment is Average Browsers.

## Scenario 4 - Lower exit and bounce rates

This tests the model's response to two lower early-exit signals.

| Feature | Original | Modified |
|---|---|---|
| ProductRelated | 18 | 18 |
| ProductRelated_Duration (s) | 617 | 617 |
| PageValues | 0.0 | 0.0 |
| BounceRates | 0.003 | 0.000 |
| ExitRates | 0.025 | 0.005 |
| VisitorType | Returning_Visitor | Returning_Visitor |
| Weekend | Weekday | Weekday |
| TotalPages (derived) | 19 | 19 |

The modeled probability changes from **7.0%** to
**7.8%** (**+0.9 percentage points**).
The original segment is Average Browsers and the modified segment is Average Browsers.


---

## How to reproduce

1. Start the app with `python -m streamlit run app/app.py`.
2. Open **What-If Simulator**.
3. Choose a preset (the sliders fill in) and read the two probabilities.

## Important interpretation note

Model predictions do not establish causation. An intervention would need a
controlled test to measure its effect in the store. PageValues is a
transaction-derived model input, so its scenario is a sensitivity check.
