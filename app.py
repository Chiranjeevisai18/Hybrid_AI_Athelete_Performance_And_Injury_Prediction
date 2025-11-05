# app.py
import streamlit as st
import pandas as pd
import pickle
import xgboost as xgb
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# Page Config
st.set_page_config(page_title="Athlete Monitoring App", layout="centered")

# Title
st.title("🏃‍♂️ Athlete Injury Prediction and Performance Analysis")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.selectbox("Choose a Page:", ["Upload & Train Model", "Predict Injury Risk", "Performance Visualization"])

# Model file path
model_path = "model/xgb_model.pkl"

# Create model folder if not exists
os.makedirs("model", exist_ok=True)

# Upload and Train Page
if page == "Upload & Train Model":
    st.header("📥 Upload Dataset & Train Model")
    uploaded_train_file = st.file_uploader("Upload Training Data (CSV)", type=["csv"])

    if uploaded_train_file is not None:
        df_train = pd.read_csv(uploaded_train_file)
        st.subheader("Training Data Preview")
        st.write(df_train.head())

        if st.button("Train XGBoost Model"):
            X = df_train[['HeartRate', 'Steps', 'Workload', 'Fatigue']]
            y = df_train['Injury']

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
            model.fit(X_train, y_train)

            # Save model
            pickle.dump(model, open(model_path, 'wb'))

            # Evaluate model
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            st.success(f"✅ Model trained successfully! Accuracy: {acc:.2f}")

# Predict Injury Risk Page
elif page == "Predict Injury Risk":
    st.header("⚡ Predict Injury Risk for Athletes")
    uploaded_pred_file = st.file_uploader("Upload Athlete Data (CSV)", type=["csv"])

    if uploaded_pred_file is not None:
        df_pred = pd.read_csv(uploaded_pred_file)
        st.subheader("Prediction Data Preview")
        st.write(df_pred.head())

        # Check if model exists
        if os.path.exists(model_path):
            model = pickle.load(open(model_path, 'rb'))

            X_new = df_pred[['HeartRate', 'Steps', 'Workload', 'Fatigue']]
            preds = model.predict(X_new)

            df_pred['Predicted Injury Risk'] = preds
            st.subheader("🔮 Prediction Results")
            st.write(df_pred)

            # Download option
            csv = df_pred.to_csv(index=False).encode()
            st.download_button("Download Prediction Results", data=csv, file_name="prediction_results.csv", mime='text/csv')
        else:
            st.error("❌ Model not found. Please train the model first.")

# Performance Visualization Page
elif page == "Performance Visualization":
    st.header("📊 Athlete Performance Graphs")
    uploaded_viz_file = st.file_uploader("Upload Data for Visualization (CSV)", type=["csv"])

    if uploaded_viz_file is not None:
        df_viz = pd.read_csv(uploaded_viz_file)
        st.subheader("Visualization Data Preview")
        st.write(df_viz.head())

        st.subheader("📈 Heart Rate Over Days")
        fig1, ax1 = plt.subplots()
        ax1.plot(df_viz['Day'], df_viz['HeartRate'], color='red', marker='o')
        ax1.set_xlabel('Day')
        ax1.set_ylabel('Heart Rate (bpm)')
        ax1.set_title('Heart Rate over Days')
        st.pyplot(fig1)

        st.subheader("📈 Workload Over Days")
        fig2, ax2 = plt.subplots()
        ax2.plot(df_viz['Day'], df_viz['Workload'], color='blue', marker='x')
        ax2.set_xlabel('Day')
        ax2.set_ylabel('Workload')
        ax2.set_title('Workload Trend over Days')
        st.pyplot(fig2)

        st.subheader("📈 Fatigue Over Days")
        fig3, ax3 = plt.subplots()
        ax3.plot(df_viz['Day'], df_viz['Fatigue'], color='green', marker='^')
        ax3.set_xlabel('Day')
        ax3.set_ylabel('Fatigue')
        ax3.set_title('Fatigue Trend over Days')
        st.pyplot(fig3)

