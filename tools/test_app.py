"""Validate the saved pipelines, Streamlit controls and offline assistant.

Run from the project root: python tools/test_app.py
All OpenRouter requests are mocked. No API key or network call is needed.
"""

import json
import os
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from PIL import Image
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

BASE_DIR = Path(__file__).resolve().parent.parent
APP_PATH = BASE_DIR / "app" / "app.py"
REPORTS = BASE_DIR / "reports"
MODELS = BASE_DIR / "models"
sys.path.insert(0, str(APP_PATH.parent))
from model_utils import cluster_segment, make_session, purchase_probability  # noqa: E402

TABS = [
    "Overview", "Purchase Prediction", "Visitor Segmentation", "Data Insights",
    "Model Performance", "What-If Simulator", "AI Assistant",
]
QUESTIONS = [
    "Which features are most important for predicting purchases?",
    "Which visitor segment has the highest observed purchase rate?",
    "How does the best classification model perform on the test set?",
]
SCENARIOS = [
    {"ProductRelated": 200, "ProductRelated_Duration": 8000.0},
    {"PageValues": 60.0},
    {"VisitorType": "New_Visitor", "Weekend": "Weekend"},
    {"ExitRates": 0.005, "BounceRates": 0.0},
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_saved_models(metadata, build, purchase_model, cluster_model):
    """Rebuild the held-out dataset and verify the saved model and evidence."""
    csv_path = BASE_DIR / "data" / "online_shoppers_intention.csv"
    raw = pd.read_csv(csv_path)
    summary = metadata["dataset_summary"]
    assert raw.shape == (summary["raw_rows"], summary["columns"])
    assert int(raw.isna().sum().sum()) == summary["missing_values"]
    assert int(raw.duplicated().sum()) == summary["duplicates_removed"]
    sessions = raw.drop_duplicates().reset_index(drop=True)
    assert len(sessions) == summary["rows_after_cleaning"]
    sessions["Weekend"] = sessions["Weekend"].map({True: "Weekend", False: "Weekday"})
    sessions["TotalPages"] = sessions[["Administrative", "Informational", "ProductRelated"]].sum(axis=1)
    sessions["TotalDuration"] = sessions[["Administrative_Duration", "Informational_Duration",
                                          "ProductRelated_Duration"]].sum(axis=1)
    pages = sessions["TotalPages"]
    sessions["AvgDurationPerPage"] = sessions["TotalDuration"].div(pages.where(pages > 0)).fillna(0)

    model_features = metadata["features"]["numeric"] + metadata["features"]["categorical"]
    cluster_features = metadata["clustering"]["features_used"]
    assert model_features == list(purchase_model.feature_names_in_)
    assert cluster_features == list(cluster_model.feature_names_in_)
    assert "Revenue" not in model_features and "Revenue" not in cluster_features
    assert list(purchase_model.classes_) == [0, 1]
    target = sessions["Revenue"].astype(int)
    train, test, train_y, test_y = train_test_split(
        sessions[model_features], target, test_size=0.2,
        random_state=metadata["project"]["random_state"], stratify=target,
    )
    assert len(train) == summary["train_rows"] and len(test) == summary["test_rows"]
    assert round(float(test_y.mean()), 4) == summary["test_purchase_rate"]
    assert abs(float(test_y.mean() - train_y.mean())) < 0.001
    preprocess = purchase_model.named_steps["preprocess"]
    numeric_columns = metadata["features"]["numeric"]
    numeric_pipeline = preprocess.named_transformers_["num"]
    assert np.allclose(numeric_pipeline.named_steps["imputer"].statistics_, train[numeric_columns].median())
    assert np.allclose(numeric_pipeline.named_steps["scaler"].mean_, train[numeric_columns].mean())
    encoder = preprocess.named_transformers_["cat"].named_steps["encoder"]
    for name, learned in zip(metadata["features"]["categorical"], encoder.categories_):
        assert set(learned) == set(train[name].unique())

    probabilities = purchase_model.predict_proba(test)
    predictions = purchase_model.predict(test)
    assert probabilities.shape == (len(test), 2)
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1)
    metrics = {
        "Accuracy": accuracy_score(test_y, predictions),
        "Precision": precision_score(test_y, predictions),
        "Recall": recall_score(test_y, predictions),
        "F1": f1_score(test_y, predictions),
        "ROC_AUC": roc_auc_score(test_y, probabilities[:, 1]),
        "PR_AUC": average_precision_score(test_y, probabilities[:, 1]),
    }
    final = metadata["final_model"]
    comparison_row = pd.read_csv(REPORTS / "model_comparison.csv").set_index("Model").loc[final["name"]]
    for key, value in metrics.items():
        assert round(value, 4) == final["test_metrics"][key] == comparison_row[key], (key, value)
    cm = confusion_matrix(test_y, predictions).tolist()
    assert cm == metadata["models"][final["name"]]["confusion_matrix"]

    scaler = cluster_model.named_steps["scaler"]
    assert int(scaler.n_samples_seen_) == len(train)
    assert np.allclose(scaler.mean_, train[cluster_features].mean())
    cluster_inputs = sessions[cluster_features]
    cluster_ids = cluster_model.predict(cluster_inputs)
    assert np.array_equal(cluster_ids, cluster_model.named_steps["kmeans"].predict(scaler.transform(cluster_inputs)))
    profiles = pd.read_csv(REPORTS / "cluster_profiles.csv").set_index("Cluster")
    for profile in metadata["clustering"]["segments"]:
        cluster_id = profile["cluster"]
        assert int((cluster_ids == cluster_id).sum()) == profile["sessions"] == profiles.loc[cluster_id, "Sessions"]
        rate = round(float(target[cluster_ids == cluster_id].mean()) * 100, 1)
        assert rate == profile["purchase_rate_pct"] == profiles.loc[cluster_id, "PurchaseRate_%"]
        assert profile["name"] == profiles.loc[cluster_id, "SegmentName"]

    example = build(test.iloc[0].to_dict())
    assert list(example.columns) == model_features
    assert np.isclose(purchase_probability(purchase_model, example), probabilities[0, 1])
    expected_cluster = int(cluster_model.predict(example[cluster_features])[0])
    assert cluster_segment(cluster_model, metadata, cluster_features, example)[0] == expected_cluster
    zero_pages = build({"Administrative": 0, "Informational": 0, "ProductRelated": 0})
    assert zero_pages.at[0, "AvgDurationPerPage"] == 0.0
    assert 0 <= purchase_probability(purchase_model, zero_pages) <= 1
    print(f"Saved pipelines reproduced all six held-out metrics ({len(test)} rows) and cluster profiles.")


def metric(app, label):
    return next(item for item in app.metric if item.label == label)


def button(app, label):
    return next(item for item in app.button if item.label == label)


def assert_running(app):
    assert not app.exception, app.exception
    assert [tab.label for tab in app.tabs] == TABS


def check_streamlit(metadata, build, model, cluster_model):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}), patch("requests.post") as post:
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        assert_running(app)
        assert app.session_state["project_tab"] == "Overview"
        assert metric(app, "Sessions (cleaned)").value == f"{metadata['dataset_summary']['rows_after_cleaning']:,}"
        assert any("No OpenRouter API key" in warning.value for warning in app.warning)
        button(app, QUESTIONS[0]).click().run()
        assert_running(app)
        assert any("Add OPENROUTER_API_KEY" in item.value for item in app.error)
        post.assert_not_called()

        baseline = purchase_probability(model, build())
        app.session_state["project_tab"] = "Purchase Prediction"
        button(app, "Predict purchase probability").click().run()
        assert_running(app)
        assert app.session_state["project_tab"] == "Purchase Prediction"
        assert metric(app, "Purchase probability").value == f"{baseline * 100:.1f}%"

        row_values = {"ProductRelated": 100, "ProductRelated_Duration": 1500.0,
                      "PageValues": 40.0, "VisitorType": "New_Visitor"}
        prediction = app.tabs[1]
        prediction.slider[4].set_value(row_values["ProductRelated"])
        prediction.slider[5].set_value(row_values["ProductRelated_Duration"])
        prediction.slider[8].set_value(row_values["PageValues"])
        prediction.selectbox[1].select(row_values["VisitorType"])
        input_map = ["Administrative", "Administrative_Duration", "Informational",
                     "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
                     "BounceRates", "ExitRates", "PageValues", "SpecialDay"]
        category_map = metadata["features"]["categorical"]
        category_map = [*category_map[:2], "Weekend", *category_map[2:-1]]
        submitted = {name: item.value for name, item in zip(input_map, prediction.slider)}
        submitted.update({name: item.value for name, item in zip(category_map, prediction.selectbox)})
        expected = purchase_probability(model, build(submitted))
        button(app, "Predict purchase probability").click().run()
        assert_running(app)
        assert metric(app, "Purchase probability").value == f"{expected * 100:.1f}%"
        assert metric(app, "Prediction (threshold 0.5)").value == ("Purchase" if expected >= 0.5 else "No purchase")

        segmentation = app.tabs[2]
        segmentation.number_input[4].set_value(160)
        segmentation.number_input[5].set_value(5300.0)
        submitted = {name: item.value for name, item in zip(input_map, segmentation.number_input)}
        cluster_args = (cluster_model, metadata, metadata["clustering"]["features_used"])
        cluster_id, name = cluster_segment(*cluster_args, build(submitted))
        button(app, "Assign segment").click().run()
        assert_running(app)
        assert any(f"Segment {cluster_id}: {name}" in item.value for item in app.success)

        charts = app.multiselect[0]
        assert len(charts.options) >= 10
        for stem in charts.options:
            with Image.open(REPORTS / "figures" / f"{stem}.png") as image:
                image.verify()
        charts.set_value(charts.options).run()
        assert_running(app)
        assert len(app.tabs[3].get("imgs")) == len(charts.options)
        assert len(app.get("vega_lite_chart")) >= 8
        for name in metadata["models"]:
            app.tabs[4].selectbox[0].select(name).run()
            assert_running(app)
            assert len(app.tabs[4].get("imgs")) == 1

        for index, overrides in enumerate(SCENARIOS, start=1):
            ui_preset = app.selectbox(key="wi_preset")
            assert ui_preset.options[index].startswith(f"Scenario {index}")
            ui_preset.select(ui_preset.options[index]).run()
            assert_running(app)
            expected = purchase_probability(model, build(overrides))
            assert metric(app, "Original probability (typical session)").value == f"{baseline * 100:.1f}%"
            modified = metric(app, "Modified probability")
            assert modified.value == f"{expected * 100:.1f}%"
            assert modified.delta == f"{(expected - baseline) * 100:+.1f} points"
            print(f"What-If scenario {index}: {baseline * 100:.1f}% to {expected * 100:.1f}% "
                  f"({(expected - baseline) * 100:+.1f} pp).")

        app.slider(key="wi_pagevalues").set_value(60.0).run()
        assert_running(app)
        expected = purchase_probability(model, build({**SCENARIOS[-1], "PageValues": 60.0}))
        assert metric(app, "Modified probability").value == f"{expected * 100:.1f}%"
    print("Seven tabs, prediction, segmentation, image/chart output, model selector and What-If controls passed.")


def check_assistant(metadata, evidence):
    top = metadata["feature_importance"][0]
    segment = max(metadata["clustering"]["segments"], key=lambda s: s["purchase_rate_pct"])
    final = metadata["final_model"]
    assert evidence["dataset"] == metadata["dataset_summary"]
    assert evidence["top_features"][0]["feature"] == top["feature"]
    assert evidence["top_features"][0]["importance"] == round(top["importance"], 4)
    assert max(evidence["clustering"]["segments"], key=lambda s: s["purchase_rate_pct"]) == segment
    assert evidence["final_model"]["test_metrics"] == final["test_metrics"]
    assert evidence["final_model"]["confusion_matrix_test"] == metadata["models"][final["name"]]["confusion_matrix"]
    metrics = final["test_metrics"]
    references = [
        f"{top['feature']} ranks first, with importance {top['importance']:.4f}.",
        f"{segment['name']} has the highest observed rate: {segment['purchase_rate_pct']:.1f}%.",
        f"{final['name']} scored {metrics['F1']:.4f} F1 and {metrics['PR_AUC']:.4f} average precision.",
    ]

    env = {"OPENROUTER_API_KEY": "offline-test-key", "OPENROUTER_MODEL": "vendor/test-model"}
    with patch.dict(os.environ, env), patch("requests.post") as post:
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        for index, (question, reference) in enumerate(zip(QUESTIONS, references)):
            post.return_value = Mock(status_code=200, json=Mock(return_value={
                "choices": [{"message": {"content": reference}}],
            }))
            button(app, question).click().run()
            assert_running(app)
            assert app.chat_message[-1].markdown[0].value == reference
            (url,), kwargs = post.call_args
            assert url == "https://openrouter.ai/api/v1/chat/completions"
            assert kwargs["headers"]["Authorization"] == "Bearer offline-test-key"
            assert kwargs["json"]["model"] == "vendor/test-model"
            assert all(value > 0 for value in kwargs["timeout"])
            messages = kwargs["json"]["messages"]
            assert messages[-1] == {"role": "user", "content": question}
            assert len(messages) == 2 + 2 * index
            prompt = messages[0]["content"]
            assert "Never invent statistics" in prompt
            assert json.loads(prompt.split("PROJECT EVIDENCE (JSON):\n", 1)[1]) == evidence
        button(app, "Clear chat").click().run()
        assert_running(app)
        assert len(app.chat_message) == 0

        failures = [
            (Mock(status_code=401), None, "API key was rejected"),
            (Mock(status_code=402), None, "insufficient credits"),
            (Mock(status_code=429), None, "rate limit"),
            (Mock(status_code=400, text="offline-test-key"), None, "status 400"),
            (Mock(status_code=200, json=Mock(side_effect=ValueError)), None, "unexpected response"),
            (Mock(status_code=200, json=Mock(return_value={"choices": [{"message": {"content": None}}]})),
             None, "empty answer"),
            (None, requests.exceptions.Timeout(), "timed out"),
            (None, requests.exceptions.ConnectionError("offline-test-key"), "Could not connect"),
        ]
        for response, failure, expected in failures:
            post.return_value, post.side_effect = response, failure
            button(app, QUESTIONS[0]).click().run()
            assert_running(app)
            assert any(expected in error.value and "offline-test-key" not in error.value for error in app.error)
        post.side_effect = None
        post.return_value = Mock(status_code=401)
        with patch.dict(os.environ, {"OPENROUTER_MODEL": "YOUR_SUPPORTED_OPENROUTER_MODEL_ID"}):
            button(app, QUESTIONS[0]).click().run()
            assert_running(app)
            assert post.call_args.kwargs["json"]["model"] == "openai/gpt-4o-mini"
        post.reset_mock()
        post.return_value = Mock(status_code=404)
        with patch.dict(os.environ, {"OPENROUTER_MODEL": "vendor/test-model:batch"}):
            button(app, QUESTIONS[0]).click().run()
            assert_running(app)
            assert any("batch route is unavailable through Chat Completions" in error.value for error in app.error)
            assert post.call_count == 1
            assert post.call_args.kwargs["json"]["model"] == "vendor/test-model:batch"

    with patch.dict(os.environ), patch("requests.post", return_value=Mock(status_code=401)) as post:
        os.environ.pop("OPENROUTER_API_KEY", None)
        os.environ.pop("OPENROUTER_MODEL", None)
        app = AppTest.from_file(str(APP_PATH), default_timeout=60)
        app.secrets.update({"OPENROUTER_API_KEY": "cloud-test-key", "OPENROUTER_MODEL": "vendor/cloud-model"})
        app.run()
        button(app, QUESTIONS[0]).click().run()
        assert_running(app)
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer cloud-test-key"
        assert post.call_args.kwargs["json"]["model"] == "vendor/cloud-model"

    def load_fixture_env(path):
        assert path == BASE_DIR / ".env"
        return load_dotenv(stream=StringIO("OPENROUTER_API_KEY=env-test-key\nOPENROUTER_MODEL=vendor/env-model\n"))

    with patch.dict(os.environ), patch("dotenv.load_dotenv", side_effect=load_fixture_env), \
            patch("requests.post", return_value=Mock(status_code=401)) as post:
        os.environ.pop("OPENROUTER_API_KEY", None)
        os.environ.pop("OPENROUTER_MODEL", None)
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        button(app, QUESTIONS[0]).click().run()
        assert_running(app)
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer env-test-key"
        assert post.call_args.kwargs["json"]["model"] == "vendor/env-model"
    print("Three assistant evidence/request checks, configuration and nine API failure paths passed offline.")


def main():
    metadata = read_json(MODELS / "model_metadata.json")
    evidence = read_json(REPORTS / "assistant_context.json")
    model = joblib.load(MODELS / "best_purchase_model.joblib")
    cluster_model = joblib.load(MODELS / "clustering_model.joblib")

    def build(overrides=None):
        return make_session(metadata["input_defaults"], metadata["features"]["numeric"],
                            metadata["features"]["categorical"], overrides)

    check_saved_models(metadata, build, model, cluster_model)
    # Never load real developer credentials during offline checks. The fixture
    # in check_assistant exercises the loader using mock credentials only.
    with patch("dotenv.load_dotenv", return_value=False):
        check_streamlit(metadata, build, model, cluster_model)
        check_assistant(metadata, evidence)


if __name__ == "__main__":
    main()
