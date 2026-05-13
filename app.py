from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load saved artifact
with open("beat_flag_model.pkl", "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
feature_cols = artifact["features"]
threshold = artifact.get("threshold", 0.5)


def build_feature_row(form_data):
    eps_est = float(form_data["eps_est"])
    dividend = float(form_data["dividend"])
    prev_surprise = float(form_data["prev_surprise"])
    prev_beat = int(form_data["prev_beat"])
    beat_rate_4 = float(form_data["beat_rate_4"])
    beat_rate_8 = float(form_data["beat_rate_8"])
    avg_surprise_4 = float(form_data["avg_surprise_4"])
    prev_eps_est = float(form_data["prev_eps_est"])
    fiscal_qtr = int(form_data["fiscal_qtr"])
    release_time = form_data["release_time"]

    # Derived features
    has_dividend = 1 if dividend > 0 else 0
    eps_est_change = eps_est - prev_eps_est
    eps_est_pct_change = eps_est_change / abs(prev_eps_est) if prev_eps_est != 0 else 0
    eps_est_negative = 1 if eps_est < 0 else 0

    # Release time one-hot encoding
    release_post = 1 if release_time == "post" else 0
    release_pre = 1 if release_time == "pre" else 0
    release_unknown = 1 if release_time == "unknown" else 0

    # Quarter one-hot encoding
    q_1 = 1 if fiscal_qtr == 1 else 0
    q_2 = 1 if fiscal_qtr == 2 else 0
    q_3 = 1 if fiscal_qtr == 3 else 0
    q_4 = 1 if fiscal_qtr == 4 else 0

    row = {
        "eps_est": eps_est,
        "dividend": dividend,
        "has_dividend": has_dividend,
        "prev_surprise": prev_surprise,
        "prev_beat": prev_beat,
        "beat_rate_4": beat_rate_4,
        "beat_rate_8": beat_rate_8,
        "avg_surprise_4": avg_surprise_4,
        "prev_eps_est": prev_eps_est,
        "eps_est_change": eps_est_change,
        "eps_est_pct_change": eps_est_pct_change,
        "eps_est_negative": eps_est_negative,
        "fiscal_qtr": fiscal_qtr,
        "release_post": release_post,
        "release_pre": release_pre,
        "release_unknown": release_unknown,
        "q_1": q_1,
        "q_2": q_2,
        "q_3": q_3,
        "q_4": q_4
    }

    # Ensure exact order
    df = pd.DataFrame([[row[col] for col in feature_cols]], columns=feature_cols)
    return df


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_df = build_feature_row(request.form)

        pred_class = model.predict(input_df)[0]
        pred_prob = model.predict_proba(input_df)[0][1]

        if pred_prob >= 0.70:
            suggestion = "Positive outlook — Consider Buy"
        elif pred_prob >= 0.50:
            suggestion = "Moderate outlook — Hold / Monitor"
        else:
            suggestion = "Cautious outlook — Not favorable"

        return render_template(
            "index.html",
            prediction_text=f"Predicted beat_flag: {pred_class}",
            probability_text=f"Probability of beating earnings: {pred_prob:.2%}",
            suggestion_text=f"Investment suggestion: {suggestion}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Error occurred during prediction.",
            probability_text=str(e),
            suggestion_text=""
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=80, debug=True)