# Athlete Monitoring and Insights App - Enhanced with Context-Aware Gemini AI

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import os, json, requests
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from datetime import datetime
# Load Gemini API Key from environment variable
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# --- GEMINI API Setup ---


def ask_gemini(prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(url, headers=headers, data=json.dumps(payload))
    if response.status_code == 200:
        result = response.json()
        return result['candidates'][0]['content']['parts'][0]['text']
    else:
        return "Error: Unable to fetch Gemini insights."

# --- Configurations ---
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")
META_PATH = os.path.join(MODEL_DIR, "meta.json")
os.makedirs(MODEL_DIR, exist_ok=True)

ACCURACY_THRESHOLD = 0.75
st.set_page_config(page_title="Athlete Monitoring & Insights", layout="wide")

# --- Initialize Session State ---
if 'athlete_context' not in st.session_state:
    st.session_state.athlete_context = {
        'uploaded_data': None,
        'predictions': None,
        'model_accuracy': None,
        'model_meta': None,
        'recent_trends': {},
        'chat_history': [],
        'anomalies': [],
        'feature_importance': {}
    }

# --- Helper Functions ---
def model_exists():
    return os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)

def convert_to_serializable(obj):
    """Recursively convert numpy/pandas types to Python native types"""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    else:
        return obj

def save_model_and_meta(model, meta):
    pickle.dump(model, open(MODEL_PATH, 'wb'))
    meta_serializable = convert_to_serializable(meta)
    json.dump(meta_serializable, open(META_PATH, 'w'))

def load_model_and_meta():
    if not model_exists():
        return None, None
    model = pickle.load(open(MODEL_PATH, 'rb'))
    meta = json.load(open(META_PATH, 'r'))
    return model, meta

# --- Context Building Functions ---
def analyze_data_trends(df):
    """Analyze athlete data and extract insights"""
    trends = {}
    anomalies = []
    
    if 'Fatigue' in df.columns:
        trends['avg_fatigue'] = df['Fatigue'].mean()
        trends['recent_fatigue'] = df['Fatigue'].tail(7).mean() if len(df) >= 7 else df['Fatigue'].mean()
        trends['fatigue_trend'] = 'increasing' if trends['recent_fatigue'] > trends['avg_fatigue'] else 'decreasing'
        
        # Detect fatigue spikes
        fatigue_threshold = df['Fatigue'].mean() + 1.5 * df['Fatigue'].std()
        high_fatigue_days = df[df['Fatigue'] > fatigue_threshold]
        if len(high_fatigue_days) > 0:
            anomalies.append(f"High fatigue detected on {len(high_fatigue_days)} days")
    
    if 'Workload' in df.columns:
        trends['avg_workload'] = df['Workload'].mean()
        trends['recent_workload'] = df['Workload'].tail(7).mean() if len(df) >= 7 else df['Workload'].mean()
        trends['workload_trend'] = 'increasing' if trends['recent_workload'] > trends['avg_workload'] else 'decreasing'
        
        # Detect sudden workload changes
        if len(df) >= 7:
            workload_change = (trends['recent_workload'] - trends['avg_workload']) / trends['avg_workload'] * 100
            if abs(workload_change) > 20:
                anomalies.append(f"Workload changed by {workload_change:.1f}% in last 7 days")
    
    if 'HeartRate' in df.columns:
        trends['avg_heart_rate'] = df['HeartRate'].mean()
        trends['recent_heart_rate'] = df['HeartRate'].tail(7).mean() if len(df) >= 7 else df['HeartRate'].mean()
    
    if 'Steps' in df.columns:
        trends['avg_steps'] = df['Steps'].mean()
        trends['total_steps'] = df['Steps'].sum()
    
    return trends, anomalies

def build_context_string():
    """Build comprehensive context from session state"""
    context_parts = ["=== ATHLETE DATA CONTEXT ===\n"]
    
    ctx = st.session_state.athlete_context
    
    # Model information
    if ctx['model_accuracy'] is not None:
        context_parts.append(f"✓ Model Status: Trained and active")
        context_parts.append(f"✓ Model Accuracy: {ctx['model_accuracy']:.2%}")
    
    if ctx['model_meta']:
        context_parts.append(f"✓ Monitored Features: {', '.join(ctx['model_meta']['features'])}")
    
    # Data overview
    if ctx['uploaded_data'] is not None:
        df = ctx['uploaded_data']
        context_parts.append(f"\n--- Dataset Overview ---")
        context_parts.append(f"Total Days Monitored: {len(df)}")
        context_parts.append(f"Data Range: Day {df['Day'].min() if 'Day' in df.columns else 1} to Day {df['Day'].max() if 'Day' in df.columns else len(df)}")
    
    # Trends
    if ctx['recent_trends']:
        context_parts.append(f"\n--- Performance Trends ---")
        trends = ctx['recent_trends']
        
        if 'avg_fatigue' in trends:
            context_parts.append(f"Fatigue Level: {trends['avg_fatigue']:.2f} (avg) | {trends['recent_fatigue']:.2f} (recent 7 days)")
            context_parts.append(f"Fatigue Trend: {trends['fatigue_trend'].upper()}")
        
        if 'avg_workload' in trends:
            context_parts.append(f"Workload: {trends['avg_workload']:.2f} (avg) | {trends['recent_workload']:.2f} (recent 7 days)")
            context_parts.append(f"Workload Trend: {trends['workload_trend'].upper()}")
        
        if 'avg_heart_rate' in trends:
            context_parts.append(f"Heart Rate: {trends['avg_heart_rate']:.1f} bpm (avg)")
        
        if 'total_steps' in trends:
            context_parts.append(f"Total Steps: {trends['total_steps']:,.0f}")
    
    # Predictions
    if ctx['predictions'] is not None:
        pred_df = ctx['predictions']
        if 'Predicted_Injury_Risk' in pred_df.columns:
            injury_count = pred_df['Predicted_Injury_Risk'].sum()
            injury_pct = (injury_count / len(pred_df)) * 100
            context_parts.append(f"\n--- Injury Risk Predictions ---")
            context_parts.append(f"High-Risk Days Predicted: {injury_count} out of {len(pred_df)} ({injury_pct:.1f}%)")
    
    # Anomalies
    if ctx['anomalies']:
        context_parts.append(f"\n--- ⚠️ Alerts & Anomalies ---")
        for anomaly in ctx['anomalies']:
            context_parts.append(f"• {anomaly}")
    
    # Feature importance
    if ctx['feature_importance']:
        context_parts.append(f"\n--- Key Performance Indicators ---")
        sorted_features = sorted(ctx['feature_importance'].items(), key=lambda x: x[1], reverse=True)
        for feat, importance in sorted_features[:3]:
            context_parts.append(f"• {feat}: {importance:.3f} importance")
    
    return "\n".join(context_parts)

def get_suggested_questions():
    """Generate contextual questions based on available data"""
    questions = []
    ctx = st.session_state.athlete_context
    
    if ctx['recent_trends']:
        trends = ctx['recent_trends']
        if 'fatigue_trend' in trends and trends['fatigue_trend'] == 'increasing':
            questions.append("Why is my fatigue increasing and what should I do?")
        if 'workload_trend' in trends and trends['workload_trend'] == 'increasing':
            questions.append("Is my current workload sustainable?")
    
    if ctx['predictions'] is not None:
        questions.append("What's my injury risk for the next week?")
        questions.append("Which days should I reduce training intensity?")
    
    if ctx['anomalies']:
        questions.append("What do these anomalies mean for my training?")
    
    # Default questions
    questions.extend([
        "How can I optimize my recovery?",
        "What's the ideal training load progression?",
        "How do I prevent overtraining?"
    ])
    
    return questions[:6]  # Return top 6 questions

def ask_gemini_with_context(user_query):
    """Enhanced Gemini call with full app context"""
    context = build_context_string()
    
    # Add conversation history (last 3 exchanges)
    history = ""
    if st.session_state.athlete_context['chat_history']:
        history = "\n--- Recent Conversation ---\n"
        for exchange in st.session_state.athlete_context['chat_history'][-3:]:
            history += f"User: {exchange['user']}\nAI: {exchange['ai'][:200]}...\n\n"
    
    full_prompt = f"""You are an expert sports science AI assistant specializing in athlete performance optimization and injury prevention.

{context}

{history}

USER QUESTION:
{user_query}

INSTRUCTIONS:
- Provide specific, actionable insights based on the athlete's ACTUAL data shown above
- Reference specific metrics from the context when making recommendations
- If trends show concerning patterns, explain the risks and provide mitigation strategies
- Be concise but thorough
- Use evidence-based sports science principles
- If data is insufficient, acknowledge it and provide general guidance

Respond in a supportive, coach-like tone."""
    
    response = ask_gemini(full_prompt)
    
    # Store in chat history
    st.session_state.athlete_context['chat_history'].append({
        'user': user_query,
        'ai': response,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    
    return response

# --- Model Training ---
def train_model(df, features, label_col):
    X = df[features].fillna(df.median())
    y = df[label_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    
    # Store feature importance (convert to native Python floats)
    feature_importance = {feat: float(imp) for feat, imp in zip(features, model.feature_importances_)}
    
    meta = {
        "features": features, 
        "label": label_col, 
        "scaler_mean": scaler.mean_.tolist(), 
        "scaler_var": scaler.var_.tolist(),
        "feature_importance": feature_importance
    }
    save_model_and_meta(model, meta)
    
    # Update session state
    st.session_state.athlete_context['model_accuracy'] = acc
    st.session_state.athlete_context['model_meta'] = meta
    st.session_state.athlete_context['feature_importance'] = feature_importance
    
    return model, meta, acc

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
if not model_exists():
    page = st.sidebar.radio("Go to", ["🏠 Home", "🛠️ Train Model"])
else:
    page = st.sidebar.radio("Go to", ["🏠 Home", "🛠️ Train Model", "🩺 Predict & Evaluate", "📊 Analytics & Insights", "💬 AI Coach Chat"])

# Display context summary in sidebar
if st.session_state.athlete_context['uploaded_data'] is not None:
    st.sidebar.markdown("---")
    st.sidebar.markdown("**📊 Quick Stats**")
    trends = st.session_state.athlete_context['recent_trends']
    if 'avg_fatigue' in trends:
        st.sidebar.metric("Avg Fatigue", f"{trends['avg_fatigue']:.1f}", 
                         delta=f"{trends['recent_fatigue']-trends['avg_fatigue']:.1f}")
    if 'avg_workload' in trends:
        st.sidebar.metric("Avg Workload", f"{trends['avg_workload']:.1f}",
                         delta=f"{trends['recent_workload']-trends['avg_workload']:.1f}")

# --- Home ---
if page == "🏠 Home":
    st.title("🏃‍♂️ Athlete Performance and Injury Risk Monitoring")
    st.image("https://images.unsplash.com/photo-1571019613454-1cb2f99b2d8b", use_container_width=True)
    st.markdown("""
    ### Welcome to the Athlete Monitoring & Insights Platform
    This platform empowers coaches and athletes to:
    - Train custom injury prediction models using real athlete data.
    - Evaluate performance, fatigue, and workload trends.
    - Generate AI-powered training recommendations using **Google Gemini with contextual awareness**.
    - Visualize and interpret performance data to make data-driven decisions.
    
    ### 🆕 Enhanced AI Features
    - **Context-Aware Chat**: Gemini AI now has full access to your athlete data, trends, and predictions
    - **Smart Suggestions**: Get personalized question recommendations based on your data
    - **Conversation Memory**: AI remembers your recent discussions for continuity
    - **Anomaly Detection**: Automatic alerts for concerning patterns in your data
    """)
    if model_exists():
        st.success("✅ Model trained and ready for predictions and insights.")
    else:
        st.warning("⚠️ Please train a model first to unlock prediction and analysis features.")

# --- Train Model ---
elif page == "🛠️ Train Model":
    st.header("🧩 Train Your Injury Prediction Model")
    
    # Check if model already exists
    if model_exists():
        st.warning("⚠️ A trained model already exists!")
        col1, col2 = st.columns(2)
        with col1:
            st.info("**Current Model Info:**")
            existing_model, existing_meta = load_model_and_meta()
            if existing_meta:
                st.json({
                    "features": existing_meta.get('features', []),
                    "label": existing_meta.get('label', 'N/A'),
                    "accuracy": st.session_state.athlete_context.get('model_accuracy', 'N/A')
                })
        with col2:
            st.error("**Retrain Warning:**")
            st.markdown("- This will overwrite the existing model\n- Previous predictions may become invalid\n- Backup your current model if needed")
        
        retrain_confirm = st.checkbox("⚠️ I understand and want to retrain the model", value=False)
        if not retrain_confirm:
            st.info("👆 Check the box above to proceed with retraining, or navigate to other pages to use the existing model.")
            st.stop()  # Stop execution here if not confirmed
    
    st.markdown("Upload a CSV with labeled injury outcomes to train a robust model.")
    uploaded_file = st.file_uploader("Upload Training Data", type='csv')
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.dataframe(df.head())
        
        # Update context with training data
        st.session_state.athlete_context['uploaded_data'] = df
        trends, anomalies = analyze_data_trends(df)
        st.session_state.athlete_context['recent_trends'] = trends
        st.session_state.athlete_context['anomalies'] = anomalies
        
        features = st.multiselect("Select Features", [c for c in df.columns if c != 'Injury'], default=['HeartRate','Steps','Workload','Fatigue'])
        label = st.selectbox("Select Label Column", options=['Injury'] if 'Injury' in df.columns else df.columns)
        
        button_label = "🔄 Retrain Model" if model_exists() else "Train Model"
        if st.button(button_label):
            with st.spinner("Training the model..."):
                model, meta, acc = train_model(df, features, label)
                st.success(f"✅ Model trained successfully! Accuracy: {acc:.2f}")
                st.json(meta)
                fig, ax = plt.subplots()
                sns.barplot(x=model.feature_importances_, y=features, ax=ax)
                ax.set_title("Feature Importance")
                st.pyplot(fig)
                st.balloons()

# --- Predict & Evaluate ---
elif page == "🩺 Predict & Evaluate":
    model, meta = load_model_and_meta()
    if model is None:
        st.error("⚠️ Please train a model first.")
    else:
        # Load meta into context
        st.session_state.athlete_context['model_meta'] = meta
        if 'feature_importance' in meta:
            st.session_state.athlete_context['feature_importance'] = meta['feature_importance']
        
        st.header("📊 Evaluate or Predict Injury Risk")
        eval_file = st.file_uploader("Upload Labeled Evaluation Dataset", type='csv')
        if eval_file:
            df_eval = pd.read_csv(eval_file)
            st.dataframe(df_eval.head())
            
            # Update context
            st.session_state.athlete_context['uploaded_data'] = df_eval
            trends, anomalies = analyze_data_trends(df_eval)
            st.session_state.athlete_context['recent_trends'] = trends
            st.session_state.athlete_context['anomalies'] = anomalies
            
            if st.button("Evaluate Model"):
                features = meta['features']
                label = meta['label']
                X = df_eval[features].fillna(df_eval.median())
                y = df_eval[label]
                scaler = StandardScaler()
                scaler.mean_ = np.array(meta['scaler_mean'])
                scaler.var_ = np.array(meta['scaler_var'])
                scaler.scale_ = np.sqrt(scaler.var_)
                X_scaled = (X - scaler.mean_) / scaler.scale_
                preds = model.predict(X_scaled)
                acc = accuracy_score(y, preds)
                
                # Update context
                st.session_state.athlete_context['model_accuracy'] = acc
                
                st.success(f"Model Accuracy: {acc:.2f}")
                st.pyplot(sns.heatmap(confusion_matrix(y, preds), annot=True, fmt='d', cmap='Blues').figure)
                st.text(classification_report(y, preds))
                if acc < ACCURACY_THRESHOLD:
                    st.warning("Accuracy below threshold. Consider retraining or tuning the model.")
                if st.button("🧠 Generate AI Insights"):
                    report_prompt = f"Analyze evaluation results with accuracy {acc:.2f} and provide coaching recommendations based on workload, fatigue, and injury risk trends."
                    ai_text = ask_gemini_with_context(report_prompt)
                    st.markdown(f"### Gemini AI Evaluation Insights:\n{ai_text}")

        st.markdown("---")
        unlabeled_file = st.file_uploader("Upload Unlabeled Dataset for Prediction", type='csv')
        if unlabeled_file:
            df = pd.read_csv(unlabeled_file)
            st.dataframe(df.head())
            
            # Update context
            st.session_state.athlete_context['uploaded_data'] = df
            trends, anomalies = analyze_data_trends(df)
            st.session_state.athlete_context['recent_trends'] = trends
            st.session_state.athlete_context['anomalies'] = anomalies
            
            if st.button("Predict Injury Risk"):
                features = meta['features']
                scaler = StandardScaler()
                scaler.mean_ = np.array(meta['scaler_mean'])
                scaler.var_ = np.array(meta['scaler_var'])
                scaler.scale_ = np.sqrt(scaler.var_)
                X_scaled = (df[features] - scaler.mean_) / scaler.scale_
                df['Predicted_Injury_Risk'] = model.predict(X_scaled)
                
                # Update context with predictions
                st.session_state.athlete_context['predictions'] = df
                
                st.success("✅ Predictions completed.")
                st.download_button("Download Predictions", df.to_csv(index=False), file_name="predictions.csv")
                st.dataframe(df)

# --- Analytics & Insights ---
elif page == "📊 Analytics & Insights":
    model, meta = load_model_and_meta()
    if model is None:
        st.error("⚠️ Please train the model first.")
    else:
        st.header("📈 Performance & Workload Analytics")
        uploaded_file = st.file_uploader("Upload Data for Analysis", type='csv')
        if uploaded_file:
            data = pd.read_csv(uploaded_file)
            st.dataframe(data.head())
            
            # Update context
            st.session_state.athlete_context['uploaded_data'] = data
            trends, anomalies = analyze_data_trends(data)
            st.session_state.athlete_context['recent_trends'] = trends
            st.session_state.athlete_context['anomalies'] = anomalies

            st.subheader("❤️ Heart Rate Trends")
            fig, ax = plt.subplots()
            sns.lineplot(data=data, x='Day', y='HeartRate', ax=ax, color='red', marker='o')
            ax.set_ylabel("Heart Rate")
            st.pyplot(fig)

            st.subheader("💪 Workload Trends")
            fig, ax = plt.subplots()
            sns.lineplot(data=data, x='Day', y='Workload', ax=ax, color='green', marker='x')
            ax.set_ylabel("Workload Index")
            st.pyplot(fig)

            st.subheader("😩 Fatigue Trends")
            fig, ax = plt.subplots()
            sns.barplot(data=data, x='Day', y='Fatigue', palette='coolwarm', ax=ax)
            ax.set_ylabel("Fatigue Level")
            plt.xticks(rotation=90)
            st.pyplot(fig)

            if st.button("🧠 Generate AI Analysis"):
                prompt = f"Analyze the performance trends based on workload, fatigue, and heart rate, suggesting strategies to optimize training and reduce injury risk."
                insights = ask_gemini_with_context(prompt)
                st.markdown(f"### Gemini AI Performance Insights:\n{insights}")

# --- Enhanced Gemini Chat ---
elif page == "💬 AI Coach Chat":
    st.header("💬 Context-Aware AI Coach Assistant")
    st.markdown("Ask questions about your training, recovery, or injury prevention. The AI has full access to your uploaded data and predictions.")
    
    # Show current context summary
    with st.expander("📊 View Current Data Context"):
        st.text(build_context_string())
    
    # Suggested questions
    st.subheader("💡 Suggested Questions")
    suggested = get_suggested_questions()
    cols = st.columns(2)
    for i, question in enumerate(suggested):
        if cols[i % 2].button(question, key=f"suggest_{i}"):
            st.session_state['selected_question'] = question
    
    # Chat input
    user_input = st.text_area("Type your question here:", 
                              value=st.session_state.get('selected_question', ''),
                              height=100)
    
    col1, col2 = st.columns([1, 5])
    with col1:
        ask_button = st.button("Ask Gemini", type="primary")
    with col2:
        if st.button("Clear History"):
            st.session_state.athlete_context['chat_history'] = []
            st.rerun()
    
    if ask_button and user_input.strip():
        with st.spinner("🤔 AI Coach is analyzing..."):
            response = ask_gemini_with_context(user_input)
            st.markdown("### 🤖 AI Coach Response:")
            st.markdown(response)
    
    # Display chat history
    if st.session_state.athlete_context['chat_history']:
        st.markdown("---")
        st.subheader("📜 Conversation History")
        for i, exchange in enumerate(reversed(st.session_state.athlete_context['chat_history'])):
            with st.expander(f"💬 {exchange['user'][:60]}... ({exchange['timestamp']})"):
                st.markdown(f"**You:** {exchange['user']}")
                st.markdown(f"**AI Coach:** {exchange['ai']}")