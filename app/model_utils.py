"""Small shared helpers for building sessions and running the saved models.

Both the Streamlit app and the documentation scripts use these functions, so the
demo numbers in the documents match what the app shows.
"""

import pandas as pd


def make_session(defaults, numeric, categorical, overrides=None):
    """Build one valid session row from defaults + changes.

    The engineered features are always recalculated from the page counts and
    durations, so the model never receives inconsistent inputs.
    """
    session = dict(defaults)
    if overrides:
        session.update(overrides)

    session["TotalPages"] = (session["Administrative"]
                             + session["Informational"]
                             + session["ProductRelated"])
    session["TotalDuration"] = (session["Administrative_Duration"]
                                + session["Informational_Duration"]
                                + session["ProductRelated_Duration"])
    session["AvgDurationPerPage"] = (
        session["TotalDuration"] / session["TotalPages"]
        if session["TotalPages"] > 0 else 0.0)

    columns = list(numeric) + list(categorical)
    return pd.DataFrame([[session[col] for col in columns]], columns=columns)


def purchase_probability(model, session_df):
    return float(model.predict_proba(session_df)[0, 1])


def cluster_segment(cluster_model, metadata, cluster_features, session_df):
    cluster_id = int(cluster_model.predict(session_df[cluster_features])[0])
    name = next(segment["name"] for segment in metadata["clustering"]["segments"]
                if segment["cluster"] == cluster_id)
    return cluster_id, name
