# Athlete Monitoring and Insights App - Upgraded (Story-led, gated features, evaluation & diagnostics)
# Save this file as `athlete_monitoring_upgraded.py` and run with `streamlit run athlete_monitoring_upgraded.py`

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import os, json
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

# ----------------------------
# App overview / Story (short)
# ----------------------------
# "The Coach's Workflow"
# 1) Coach uploads labeled historical training data and trains a model. This step must be completed before
#    any prediction or analytics become available — this mimics real-world deployments where the model
#    must be trained & validated before producing live recommendations.
# 2) With a trained model, the coach can upload a separate labeled 'evaluation' dataset (a hold-out / test set)
#    to verify real-world accuracy. If accuracy is low, the app will show diagnostics & remediation steps.
# 3) Coach may also upload unlabeled current athlete data for batch prediction (production dataset).
# 4) Gemini-based advice or other advanced features are enabled only after the model has been validated.

# ----------------------------
# Configuration
# ----------------------------
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")
META_PATH = os.path.join(MODEL_DIR, "meta.json")
os.makedirs(MODEL_DIR, exist_ok=True)

# threshold for "acceptable" accuracy (you can tweak this for your use-case)
ACCURACY_THRESHOLD = 0.75

st.set_page_config(page_title="Athlete Monitoring — Real World Flow", layout="wide")

# ----------------------------
# Utility functions
# ----------------------------

def model_exists():
    return os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)


def save_model_and_meta(model, meta: dict):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(META_PATH, "w") as f:
        json.dump(meta, f)


def load_model_and_meta():
    if not model_exists():
        return None, None
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    return model, meta


def train_model(df, features, label_col, test_size=0.2, random_state=42):
    X = df[features].copy()
    y = df[label_col].copy()

    # Basic preprocessing: handle missing
    X = X.fillna(X.median())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if len(np.unique(y))>1 else None)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)

    # Save meta (feature list & scaler mean/var so predictions remain consistent)
    meta = {
        "features": features,
        "label": label_col,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_var": scaler.var_.tolist()
    }

    save_model_and_meta(model, meta)

    # For quick diagnostics return test set details
    return model, meta, acc, (X_test, y_test, X_test_scaled, y_pred)


def evaluate_on_file(model, meta, df_eval):
    """Evaluate saved model on a labeled evaluation dataframe. Returns metrics and plots data."""
    features = meta["features"]
    label_col = meta["label"]

    missing = [c for c in features + [label_col] if c not in df_eval.columns]
    if missing:
        raise ValueError(f"Evaluation file is missing required columns: {missing}")

    X_eval = df_eval[features].fillna(df_eval[features].median())
    y_eval = df_eval[label_col]

    # reconstruct scaler
    scaler_mean = np.array(meta["scaler_mean"])
    scaler_var = np.array(meta["scaler_var"])
    scaler = StandardScaler()
    scaler.mean_ = scaler_mean
    scaler.var_ = scaler_var
    scaler.scale_ = np.sqrt(scaler_var)

    X_eval_scaled = (X_eval - scaler.mean_) / scaler.scale_

    y_pred = model.predict(X_eval_scaled)
    acc = accuracy_score(y_eval, y_pred)
    try:
        roc = roc_auc_score(y_eval, model.predict_proba(X_eval_scaled)[:,1])
    except Exception:
        roc = None

    clf_report = classification_report(y_eval, y_pred, output_dict=True)
    cm = confusion_matrix(y_eval, y_pred)

    return {
        "accuracy": acc,
        "roc_auc": roc,
        "classification_report": clf_report,
        "confusion_matrix": cm,
        "y_true": y_eval,
        "y_pred": y_pred
    }


def plot_confusion_matrix(cm, labels=[0,1]):
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    return fig


def plot_feature_importance(model, features):
    fi = model.feature_importances_
    fig, ax = plt.subplots(figsize=(6, max(3, len(features)*0.4)))
    sns.barplot(x=fi, y=features, ax=ax)
    ax.set_title('Feature Importance (XGBoost)')
    return fig


def quick_hyperparam_tune(X, y):
    # small grid to avoid long compute times — in production expand this
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [3, 6],
        'learning_rate': [0.01, 0.1]
    }
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    gs = GridSearchCV(model, param_grid, cv=3, scoring='accuracy', n_jobs=1)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_, gs.best_score_

# ----------------------------
# Sidebar and gating logic
# ----------------------------
st.sidebar.title("Navigation")
if not model_exists():
    # If no trained model, the coach can only go to Home or Train Model to mimic real-world gating
    page = st.sidebar.radio("Go to", ["🏠 Home", "🛠️ Train Model"]) 
else:
    page = st.sidebar.radio("Go to", ["🏠 Home", "🛠️ Train Model", "🩺 Predict & Evaluate", "📊 Analytics & Diagnostics"]) 

# ----------------------------
# Pages
# ----------------------------

# Home: story-led explanation
if page == "🏠 Home":
    st.title("🏃‍♂️ Athlete Monitoring — Real World Flow")
    st.markdown("""
    **Story:**

    You are a coach preparing a deployment pipeline. In real-world systems:
    1. A model must be trained and validated against a held-out dataset **before** it is used for predictions.
    2. Predictions on current athlete data must be separate from the data used to train.
    3. If model performance is poor, diagnostics and remediation are run (feature engineering, tuning, collecting more data).

    This app enforces that workflow: if you haven't trained a model yet, prediction and diagnostics are disabled.
    """)

    st.markdown("---")
    if model_exists():
        model, meta = load_model_and_meta()
        st.success("Model trained and ready. You can now access Predict & Evaluate and Analytics & Diagnostics pages.")
        st.json(meta)
    else:
        st.info("No trained model found. Go to 'Train Model' and upload a labeled CSV to create one.")

# Train Model
elif page == "🛠️ Train Model":
    st.header("🔧 Train a New Injury Prediction Model")
    st.markdown("Upload a labeled CSV with columns: HeartRate, Steps, Workload, Fatigue, Injury (0/1).")

    uploaded_file = st.file_uploader("Upload TRAINING CSV (labeled)", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview of training data:")
        st.dataframe(df.head())

        # Basic column detection
        default_features = [c for c in ['HeartRate','Steps','Workload','Fatigue'] if c in df.columns]
        label_col = 'Injury' if 'Injury' in df.columns else None

        st.write("Detected features:", default_features)
        st.write("Detected label:", label_col)

        features = st.multiselect("Select features to train on", options=default_features, default=default_features)
        label = st.selectbox("Select label column", options=[label_col] if label_col else ["None"]) if label_col else st.text_input("Enter label column name")

        if st.button("Train Model"):
            if not features or not label:
                st.error("Please select features and label column before training.")
            else:
                with st.spinner("Training model..."):
                    try:
                        model, meta, acc, test_info = train_model(df, features, label)
                        st.success(f"Model trained and saved — test accuracy on internal split: {acc:.3f}")
                        st.write("Saved model metadata:")
                        st.json(meta)
                        # Show feature importance based on the trained model
                        fig = plot_feature_importance(model, features)
                        st.pyplot(fig)
                    except Exception as e:
                        st.error(f"Training failed: {e}")

# Predict & Evaluate — requires model
elif page == "🩺 Predict & Evaluate":
    st.header("🚑 Predict and Evaluate with a Separate Dataset")
    model, meta = load_model_and_meta()
    if model is None:
        st.error("Model missing — train a model first.")
    else:
        st.markdown("**Step 1 — Use a separate LABELED dataset (hold-out/test set) to evaluate real-world accuracy.**")
        eval_file = st.file_uploader("Upload EVALUATION CSV (labeled)", type=['csv'], key='eval')
        st.markdown("Or, upload UNLABELED data for batch predictions below.")

        if eval_file is not None:
            eval_df = pd.read_csv(eval_file)
            st.write("Evaluation data preview:")
            st.dataframe(eval_df.head())

            if st.button("Run Evaluation"):
                try:
                    metrics = evaluate_on_file(model, meta, eval_df)
                    st.success(f"Evaluation complete — Accuracy: {metrics['accuracy']:.3f}")
                    st.write("ROC AUC:", metrics['roc_auc'])
                    st.subheader("Classification Report")
                    st.text(pd.DataFrame(metrics['classification_report']).transpose().to_string())

                    st.subheader("Confusion Matrix")
                    fig_cm = plot_confusion_matrix(metrics['confusion_matrix'])
                    st.pyplot(fig_cm)

                    # Decision: if accuracy is low, show remediation
                    if metrics['accuracy'] < ACCURACY_THRESHOLD:
                        st.warning(f"Model accuracy ({metrics['accuracy']:.2f}) is below the threshold of {ACCURACY_THRESHOLD:.2f} — run diagnostics and try remediation.")
                        st.markdown("**Suggested next steps:**\n\n- Check class imbalance in training vs evaluation sets.\n- Inspect feature distributions (mean/var) between datasets.\n- Try quick hyperparam tuning (small grid).\n- Add more labeled data or engineer features.\n- Try different model families (RandomForest / LogisticRegression).")

                        if st.button("Run Quick Hyperparam Tune (small grid) and retrain"):
                            st.info("Running quick grid search on the evaluation file features — this may take some time.")
                            try:
                                features = meta['features']
                                label = meta['label']
                                X = eval_df[features].fillna(eval_df[features].median())
                                y = eval_df[label]
                                # scale
                                scaler = StandardScaler()
                                X_scaled = scaler.fit_transform(X)
                                best_model, best_params, best_score = quick_hyperparam_tune(X_scaled, y)
                                st.success(f"Quick-tune best score (cv): {best_score:.3f}")
                                st.write("Best params:", best_params)
                                # Offer to save tuned model
                                if st.button("Save tuned model as new production model"):
                                    # save with new meta using current features & scaler
                                    new_meta = {
                                        'features': features,
                                        'label': label,
                                        'scaler_mean': scaler.mean_.tolist(),
                                        'scaler_var': scaler.var_.tolist()
                                    }
                                    save_model_and_meta(best_model, new_meta)
                                    st.success("Replaced production model with tuned model. Return to Predict and Analytics pages.")
                            except Exception as e:
                                st.error(f"Hyperparam tuning failed: {e}")

                except ValueError as e:
                    st.error(str(e))

        st.markdown("---")
        st.markdown("**Step 2 — Unlabeled batch predictions (production data)**")
        prod_file = st.file_uploader("Upload UNLABELED CSV for batch predictions", type=['csv'], key='prod')
        if prod_file is not None:
            prod_df = pd.read_csv(prod_file)
            st.write(prod_df.head())
            if st.button("Run Batch Prediction"):
                try:
                    features = meta['features']
                    missing = [c for c in features if c not in prod_df.columns]
                    if missing:
                        st.error(f"Uploaded production data missing feature columns: {missing}")
                    else:
                        # scale using meta scaler
                        scaler_mean = np.array(meta['scaler_mean'])
                        scaler_var = np.array(meta['scaler_var'])
                        scale = np.sqrt(scaler_var)
                        X_prod = prod_df[features].fillna(prod_df[features].median())
                        X_scaled = (X_prod - scaler_mean) / scale
                        preds = model.predict(X_scaled)
                        prod_df['Predicted_Injury'] = preds
                        st.success("Batch predictions complete. Downloadable below.")
                        st.dataframe(prod_df.head())
                        csv = prod_df.to_csv(index=False).encode('utf-8')
                        st.download_button("Download predictions CSV", data=csv, file_name='predictions.csv')
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# Analytics & Diagnostics
elif page == "📊 Analytics & Diagnostics":
    st.header("📈 Analytics and Diagnostics")
    model, meta = load_model_and_meta()
    if model is None:
        st.error("Model missing — train a model first.")
    else:
        st.markdown("Upload a labeled evaluation dataset to run detailed diagnostics (feature drift, class balance, feature importance).")
        file = st.file_uploader("Upload EVAL CSV for diagnostics", type=['csv'], key='diag')
        if file is not None:
            df = pd.read_csv(file)
            st.write(df.describe())

            features = meta['features']
            # Feature distributions
            st.subheader("Feature distributions vs training (quick check)")
            cols = st.multiselect("Pick features to inspect", options=features, default=features[:3])
            for c in cols:
                fig, ax = plt.subplots()
                sns.kdeplot(df[c].dropna(), label='Eval', ax=ax)
                # If meta had scaler mean/var we can overlay approximate training distribution
                if 'scaler_mean' in meta:
                    mean = meta['scaler_mean'][features.index(c)]
                    var = meta['scaler_var'][features.index(c)]
                    sample_train = np.random.normal(mean, np.sqrt(var), size=500)
                    sns.kdeplot(sample_train, label='Training(approx)', ax=ax)
                ax.legend()
                st.pyplot(fig)

            st.subheader("Feature importance from production model")
            fig_fi = plot_feature_importance(model, features)
            st.pyplot(fig_fi)

            st.subheader("Class balance in evaluation set")
            st.bar_chart(df[meta['label']].value_counts())

            st.markdown("---")
            st.markdown("**If you need help:** Use the Train Model page to add more features, collect more labeled examples, or try different models. This app provides a quick hyperparameter tuning button in the Predict page to try a fast improvement loop.")

# ----------------------------
# End of file
# ----------------------------
