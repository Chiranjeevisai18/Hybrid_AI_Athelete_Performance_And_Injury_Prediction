# Import necessary libraries
import streamlit as st
import pandas as pd
import pickle
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Set Streamlit page settings
st.set_page_config(page_title="Athlete Monitoring and Insights App", layout="wide")

# --- GEMINI API Setup ---
GEMINI_API_KEY = 'AIzaSyB51A6zY2KtcENceFxS0s2pXBE-dmN7Gko'

def ask_gemini(user_prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{
            "parts": [{"text": user_prompt}]
        }]
    }
    response = requests.post(url, headers=headers, data=json.dumps(payload))
    if response.status_code == 200:
        result = response.json()
        return result['candidates'][0]['content']['parts'][0]['text']
    else:
        return "Error: Unable to fetch Gemini insights."

# --- Load model if exists ---
def load_model():
    try:
        model = pickle.load(open('model/xgb_model.pkl', 'rb'))
        return model
    except FileNotFoundError:
        return None

# --- Train a new model ---
def train_model(df):
    X = df[['HeartRate', 'Steps', 'Workload', 'Fatigue']]
    y = df['Injury']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = xgb.XGBClassifier()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    pickle.dump(model, open('model/xgb_model.pkl', 'wb'))
    
    return acc

# --- Streamlit Pages ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "🛠️ Train Model", "🩺 Predict Injury Risk", "📊 Analyze Performance"])

# --- Pages ---

# Home
if page == "🏠 Home":
    st.title("🏃‍♂️ Athlete Performance and Injury Risk Monitoring")
    st.markdown("""
    This application helps athletes and coaches:
    - Upload and monitor training data.
    - Predict potential injury risks.
    - Analyze workload, fatigue, and performance trends.
    - Get **smart AI-generated recommendations** using Google's Gemini model!
    """)
    st.image("https://images.unsplash.com/photo-1571019613454-1cb2f99b2d8b", use_container_width=True)

# Train Model
elif page == "🛠️ Train Model":
    st.title("🔧 Train a New Injury Prediction Model")
    uploaded_file = st.file_uploader("Upload a CSV file to train", type="csv")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Training Data Preview:")
        st.dataframe(df.head())
        
        if st.button("Train Model"):
            acc = train_model(df)
            st.success(f"✅ Model trained successfully! Accuracy: {acc:.2f}")
    else:
        st.warning("Please upload a CSV file to train.")

# Predict Injury
elif page == "🩺 Predict Injury Risk":
    st.title("🚑 Predict Injury Risk for Uploaded Data")
    model = load_model()
    
    if model is None:
        st.error("⚠️ Please train the model first!")
    else:
        uploaded_file = st.file_uploader("Upload athlete data for injury prediction", type="csv")
        
        if uploaded_file:
            data = pd.read_csv(uploaded_file)
            st.write("Uploaded Data Preview:")
            st.dataframe(data.head())
            
            if st.button("Predict"):
                X = data[['HeartRate', 'Steps', 'Workload', 'Fatigue']]
                preds = model.predict(X)
                data['Predicted Injury Risk'] = preds
                st.success("✅ Prediction Done!")
                st.dataframe(data)
                
                # AI Recommendations
                if st.button("🧠 Generate Overall AI Report"):
                    avg_workload = data['Workload'].mean()
                    avg_fatigue = data['Fatigue'].mean()
                    injury_risk = data['Predicted Injury Risk'].sum()

                    prompt = f"""
                    Analyze the following athlete stats:
                    - Avg Workload: {avg_workload:.2f}
                    - Avg Fatigue: {avg_fatigue:.2f}
                    - Total Injuries predicted: {injury_risk}
                    
                    Provide detailed training recommendations and strategies to minimize injuries.
                    """
                    ai_report = ask_gemini(prompt)
                    st.subheader("📝 AI Insights Report:")
                    st.write(ai_report)

# Analyze Performance
elif page == "📊 Analyze Performance":
    st.title("📊 Performance and Workload Analysis")
    uploaded_file = st.file_uploader("Upload data for analysis", type="csv")
    
    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        st.write("Uploaded Data:")
        st.dataframe(data.head())
        
        # Heart Rate Plot
        st.subheader("❤️ Heart Rate Over Time")
        fig1, ax1 = plt.subplots()
        sns.lineplot(data=data, x="Day", y="HeartRate", marker="o", ax=ax1, color="red")
        ax1.set_ylabel("Heart Rate")
        ax1.set_xlabel("Day")
        st.pyplot(fig1)
        
        prompt_hr = f"Analyze Heart Rate over Days trend based on athlete data showing average heart rate patterns."
        st.write(ask_gemini(prompt_hr))
        
        # Workload Plot
        st.subheader("📈 Workload Trend")
        fig2, ax2 = plt.subplots()
        sns.area_plot = sns.lineplot(data=data, x="Day", y="Workload", marker="x", color="green", ax=ax2)
        ax2.set_ylabel("Workload Index")
        ax2.set_xlabel("Day")
        st.pyplot(fig2)
        
        prompt_workload = f"Analyze Workload trend based on the athlete data across training days and suggest improvements."
        st.write(ask_gemini(prompt_workload))
        
        # Fatigue Plot
        st.subheader("😩 Fatigue Trend")
        fig3, ax3 = plt.subplots()
        sns.barplot(x="Day", y="Fatigue", data=data, palette="coolwarm", ax=ax3)
        ax3.set_ylabel("Fatigue Level")
        ax3.set_xlabel("Day")
        plt.xticks(rotation=90)
        st.pyplot(fig3)
        
        prompt_fatigue = f"Analyze Fatigue trend across the training sessions for the athlete, highlighting areas for recovery."
        st.write(ask_gemini(prompt_fatigue))

# --- End of App ---
