import streamlit as st
import requests
import json
import os
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Aegis AI - Medical Diagnostic & RAG Engine",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend URL configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# Custom Premium Styling (Dark Mode, Glassmorphism, Modern Typography)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Top Bar/Header custom styling */
    .header-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        padding: 2.5rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.05);
        position: relative;
        overflow: hidden;
    }
    .header-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(16, 185, 129, 0.05) 0%, transparent 70%);
        pointer-events: none;
    }
    .header-title {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.05em;
        margin: 0;
        background: linear-gradient(90deg, #10b981 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* Custom Info Cards */
    .card {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 20px -8px rgba(0, 0, 0, 0.3);
    }
    .card-title {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.5rem;
        font-weight: 600;
    }
    .card-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc;
    }
    
    /* Severity Badges */
    .badge {
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        text-transform: uppercase;
    }
    .badge-low { background-color: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-medium { background-color: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-high { background-color: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.3); }
    .badge-critical { background-color: rgba(220, 38, 38, 0.25); color: #ef4444; border: 2px solid #dc2626; animation: pulse 2s infinite; }
    
    @keyframes pulse {
        0% { opacity: 0.8; }
        50% { opacity: 1; }
        100% { opacity: 0.8; }
    }
    
    /* Chat bubbles styling */
    .chat-bubble {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 0.75rem;
        line-height: 1.5;
        max-width: 85%;
    }
    .chat-user {
        background-color: #3b82f6;
        color: #ffffff;
        margin-left: auto;
        border-bottom-right-radius: 2px;
    }
    .chat-assistant {
        background-color: #1e293b;
        color: #f8fafc;
        margin-right: auto;
        border-bottom-left-radius: 2px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .chat-meta {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# App State Initialization
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(datetime.now().timestamp())
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

# Sidebar panel
with st.sidebar:
    st.markdown("### ⚕️ Aegis Healthcare AI")
    st.markdown("---")
    
    page = st.selectbox(
        "Navigation Portal",
        ["Diagnostic Predictor", "AI Medical Chat", "Medical Case Database", "ML Model Metrics", "Audit Logs & History"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### System Configuration")
    
    # Check backend health
    try:
        health_resp = requests.get(f"{BACKEND_URL}/")
        if health_resp.status_code == 200:
            health_data = health_resp.json()
            st.success("🟢 Connected to FastAPI Backend")
            st.caption(f"ML Model: **{'Ready' if health_data.get('ml_model_loaded') else 'Offline'}**")
            st.caption(f"ChromaDB: **{'Loaded' if health_data.get('chromadb_loaded') else 'Fallback'}**")
            st.caption(f"LLM (Gemini): **{'Active' if health_data.get('gemini_api_key_configured') else 'Mock Mode'}**")
        else:
            st.warning("⚠️ Backend connection issue")
    except Exception:
        st.error("🔴 Backend Server Offline")
        st.caption("Verify if FastAPI is running at localhost:8000")
        
    st.markdown("---")
    if st.button("🔄 Clear System Session"):
        st.session_state["session_id"] = str(datetime.now().timestamp())
        st.session_state["chat_messages"] = []
        st.rerun()

# Unified header
st.markdown("""
<div class="header-container">
    <h1 class="header-title">Aegis Healthcare AI</h1>
    <p class="header-subtitle">Clinical Disease Prediction & Retrieval-Augmented Generation (RAG) System</p>
</div>
""", unsafe_allow_html=True)

# ----------------- Navigation 1: Diagnostic Predictor -----------------
if page == "Diagnostic Predictor":
    st.markdown("### 🔍 Symptom Analyzer & Classifier")
    st.write("Input patient symptoms below. The system will run classification models and query the vector store for matching cases.")
    
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.markdown("#### Patient Symptoms Entry")
        
        # Suggested symptom tags for user convenience
        predefined_symptoms = [
            "fever", "cough", "dry cough", "headache", "shortness of breath", "chills", "fatigue",
            "muscle aches", "sore throat", "loss of taste", "loss of smell", "chest pain", "wheezing",
            "increased thirst", "frequent urination", "nausea", "vomiting", "watery diarrhea",
            "stomach cramps", "weight loss", "joint pain", "stiffness", "burning urination", "sudden abdominal pain"
        ]
        
        selected_symptoms = st.multiselect(
            "Select presenting symptoms (optional checklist):",
            predefined_symptoms
        )
        
        # Text input for detailed natural language description
        symptoms_text_input = st.text_area(
            "Describe the patient's symptoms in detail:",
            value=", ".join(selected_symptoms) if selected_symptoms else "",
            placeholder="e.g. Patient presents with high fever, sore throat, and severe dry cough since yesterday."
        )
        
        submit_btn = st.button("Run Diagnostic Analysis", type="primary", use_container_width=True)
        
    with col2:
        if submit_btn:
            if not symptoms_text_input.strip():
                st.error("Please enter symptoms before running analysis.")
            else:
                with st.spinner("Analyzing symptoms and retrieving clinical data..."):
                    try:
                        # Post request to FastAPI /predict
                        response = requests.post(
                            f"{BACKEND_URL}/predict",
                            json={"symptoms": symptoms_text_input}
                        )
                        
                        if response.status_code == 200:
                            data = response.json()
                            
                            pred_disease = data["predicted_disease"]
                            confidence = data["confidence_score"]
                            severity = data["severity_level"]
                            desc = data["description"]
                            contributions = data["symptom_contributions"]
                            recs = data["recommendations"]
                            similar_cases = data["similar_cases"]
                            
                            # Render prediction card
                            st.markdown("#### Diagnostic Output")
                            
                            # Custom visual header cards
                            sev_class = severity.lower()
                            st.markdown(f"""
                            <div class="card">
                                <div class="card-title">Predicted Disease</div>
                                <div class="card-value">{pred_disease}</div>
                                <div style="margin-top: 0.5rem;">
                                    <span class="badge badge-{sev_class}">Severity: {severity}</span>
                                    <span style="color: #94a3b8; font-size: 0.85rem; margin-left: 1rem;">Confidence Score: <b>{confidence*100:.1f}%</b></span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Disease Description
                            st.markdown(f"**Clinical Summary:** {desc}")
                            st.markdown("---")
                            
                            # Recommendations Layout
                            st.markdown("#### Treatment & Consultation Details")
                            r_col1, r_col2 = st.columns(2)
                            
                            with r_col1:
                                st.markdown("##### 💊 Prescription & Care")
                                st.info(f"**Recommended Treatments:**\n{recs['treatments']}\n\n**Medication Info:**\n{recs['medications']}")
                            
                            with r_col2:
                                st.markdown("##### 🛡️ Prevention & Precautions")
                                st.warning(f"**Preventive Measures:**\n{recs['preventive_measures']}\n\n**Doctor's Consultation Advice:**\n{recs['doctor_advice']}")
                                
                            # Display symptom contributions chart
                            st.markdown("---")
                            st.markdown("#### 📊 Explainable AI (SHAP-Like Attribution)")
                            st.write("This chart details the influence percentage of each symptom token on the classifier's diagnosis decision.")
                            
                            if contributions:
                                symptoms_keys = list(contributions.keys())
                                values = list(contributions.values())
                                
                                # Convert to percentage
                                percentages = [v * 100 for v in values]
                                
                                fig = go.Figure(go.Bar(
                                    x=percentages,
                                    y=symptoms_keys,
                                    orientation='h',
                                    marker=dict(
                                        color='rgba(16, 185, 129, 0.6)',
                                        line=dict(color='rgba(16, 185, 129, 1.0)', width=1)
                                    )
                                ))
                                
                                fig.update_layout(
                                    xaxis_title="Contribution Weight (%)",
                                    yaxis_title="Symptom Token",
                                    yaxis=dict(autorange="reversed"),
                                    margin=dict(l=10, r=10, t=10, b=10),
                                    height=200 + (len(symptoms_keys) * 25),
                                    paper_bgcolor='rgba(0,0,0,0)',
                                    plot_bgcolor='rgba(0,0,0,0)',
                                    font=dict(color='#94a3b8')
                                )
                                fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.05)')
                                fig.update_yaxes(showgrid=False)
                                
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.write("Insufficient symptoms text for explanation mapping.")
                                
                            # Display similar cases
                            st.markdown("---")
                            with st.expander("📚 Similar Case Files from Database (Vector Search Retrieval)", expanded=False):
                                if similar_cases:
                                    for idx, case in enumerate(similar_cases):
                                        st.markdown(f"**Case #{idx+1} - {case['disease_name']}**")
                                        st.caption(f"Symptoms: *{case['symptoms']}*")
                                        st.write(f"Treatments Provided: {case['treatments']}")
                                        st.write(f"Medical Advice: {case['advice']}")
                                        st.markdown("---")
                                else:
                                    st.write("No similar clinical cases retrieved.")
                                    
                        else:
                            st.error(f"Error fetching predictions: {response.text}")
                    except Exception as e:
                        st.error(f"Failed to connect to backend: {e}")
        else:
            st.info("Input symptoms and click 'Run Diagnostic Analysis' to view outcomes.")

# ----------------- Navigation 2: AI Medical Chat -----------------
elif page == "AI Medical Chat":
    st.markdown("### 💬 AI Healthcare Assistant (RAG Chatbot)")
    st.write("Engage in a conversation with our clinical AI. The bot retrieves matching records from ChromaDB and leverages Gemini Pro to answer queries.")
    
    # Retrieve existing chat history for the session
    session_id = st.session_state["session_id"]
    
    # Display Chat Area
    chat_container = st.container()
    
    # Render messages from session state
    with chat_container:
        for msg in st.session_state["chat_messages"]:
            role_class = "chat-user" if msg["role"] == "user" else "chat-assistant"
            role_name = "Patient" if msg["role"] == "user" else "Aegis AI Physician"
            st.markdown(f"""
            <div class="chat-bubble {role_class}">
                <strong>{role_name}</strong><br>
                {msg['content']}
            </div>
            """, unsafe_allow_html=True)
            
    st.markdown("---")
    
    # Input box at the bottom
    with st.form("chat_form", clear_on_submit=True):
        chat_input = st.text_input("Describe your medical question or ask about symptoms:", placeholder="e.g. What are the main warning signs of Type 2 Diabetes?")
        send_btn = st.form_submit_button("Send Query")
        
    if send_btn and chat_input.strip():
        # Append user message
        st.session_state["chat_messages"].append({"role": "user", "content": chat_input})
        st.rerun()  # Rerun to draw user message, then execute assistant response
        
    # Trigger assistant reply if last message is from user
    if st.session_state["chat_messages"] and st.session_state["chat_messages"][-1]["role"] == "user":
        last_query = st.session_state["chat_messages"][-1]["content"]
        
        with st.spinner("Retrieving scientific context and generating recommendations..."):
            try:
                # Post to FastAPI /chat
                resp = requests.post(
                    f"{BACKEND_URL}/chat",
                    json={"query": last_query, "session_id": session_id}
                )
                
                if resp.status_code == 200:
                    chat_data = resp.json()
                    bot_response = chat_data["response"]
                    retrieved_docs = chat_data["retrieved_documents"]
                    
                    # Add to session messages
                    st.session_state["chat_messages"].append({"role": "assistant", "content": bot_response})
                    
                    # Display retrieved records in sidebar/collapsible box
                    if retrieved_docs:
                        with st.sidebar:
                            st.markdown("---")
                            st.markdown("### 🔍 Retrieved Context Evidence")
                            st.write("The AI used the following database matches to ground its answer:")
                            for idx, doc in enumerate(retrieved_docs):
                                with st.expander(f"Match #{idx+1} (Dist: {doc['distance']})"):
                                    st.caption(doc["document"])
                                    
                    st.rerun()
                else:
                    st.error("Error communicating with AI endpoint.")
            except Exception as e:
                st.error(f"Failed to communicate with RAG engine: {e}")

# ----------------- Navigation 3: Medical Case Database -----------------
elif page == "Medical Case Database":
    st.markdown("### 📚 Clinical Knowledgebase Catalog")
    st.write("Browse through the base dataset containing the clinical profiles.")
    
    if os.path.exists("datasets/clinical_records.csv"):
        df_browse = pd.read_csv("datasets/clinical_records.csv")
        
        search_q = st.text_input("Filter by Disease Name:", "")
        if search_q:
            df_browse = df_browse[df_browse["disease_name"].str.contains(search_q, case=False)]
            
        st.markdown(f"Showing {len(df_browse)} records:")
        st.dataframe(df_browse, use_container_width=True)
    else:
        st.error("Clinical records dataset file not found. Ensure datasets/clinical_records.csv is generated.")

# ----------------- Navigation 4: ML Model Metrics -----------------
elif page == "ML Model Metrics":
    st.markdown("### 📊 Classifier Pipeline Performance Metrics")
    st.write("Compare the performance metrics (Accuracy, F1-Score, Precision, Recall) of trained classification models.")
    
    metrics_path = "models/model_metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)
            
        # Parse into DataFrame for display
        df_metrics = pd.DataFrame(metrics_data).T
        st.dataframe(df_metrics, use_container_width=True)
        
        # Plotly performance chart
        st.markdown("#### Performance Metrics Comparison")
        fig_metrics = go.Figure()
        
        models_names = list(metrics_data.keys())
        accuracy_vals = [metrics_data[m]["Accuracy"] for m in models_names]
        precision_vals = [metrics_data[m]["Precision"] for m in models_names]
        recall_vals = [metrics_data[m]["Recall"] for m in models_names]
        f1_vals = [metrics_data[m]["F1-Score"] for m in models_names]
        
        fig_metrics.add_trace(go.Bar(name='Accuracy', x=models_names, y=accuracy_vals, marker_color='#10b981'))
        fig_metrics.add_trace(go.Bar(name='F1-Score', x=models_names, y=f1_vals, marker_color='#3b82f6'))
        fig_metrics.add_trace(go.Bar(name='Precision', x=models_names, y=precision_vals, marker_color='#8b5cf6'))
        fig_metrics.add_trace(go.Bar(name='Recall', x=models_names, y=recall_vals, marker_color='#f59e0b'))
        
        fig_metrics.update_layout(
            barmode='group',
            yaxis_title="Score",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#94a3b8'),
            legend=dict(font=dict(color='#94a3b8'))
        )
        st.plotly_chart(fig_metrics, use_container_width=True)
        
        # Display Saved Charts
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("#### Confusion Matrix for Best Model")
            if os.path.exists("models/confusion_matrix.png"):
                st.image("models/confusion_matrix.png", use_container_width=True)
            else:
                st.write("Confusion matrix plot file not found.")
        with col_c2:
            st.markdown("#### Matplotlib Comparison Chart")
            if os.path.exists("models/metrics_comparison.png"):
                st.image("models/metrics_comparison.png", use_container_width=True)
            else:
                st.write("Comparison plot file not found.")
    else:
        st.info("Performance metrics files not found. Please train models first to view comparison graphics.")
        if st.button("🚀 Trigger Model Pipeline Training Now"):
            with st.spinner("Running classifier pipeline training..."):
                try:
                    import subprocess
                    result = subprocess.run(["python", "models/train.py"], capture_output=True, text=True)
                    if result.returncode == 0:
                        st.success("Model pipeline trained successfully! Refreshing page...")
                        st.rerun()
                    else:
                        st.error(f"Training failed: {result.stderr}")
                except Exception as e:
                    st.error(f"Failed to start training script: {e}")

# ----------------- Navigation 5: Audit Logs & History -----------------
elif page == "Audit Logs & History":
    st.markdown("### 📋 System Audit Logs & Diagnostics")
    st.write("Logs and analytics for predictions, search requests, and healthcare queries stored securely in SQLite.")
    
    tab1, tab2 = st.tabs(["Prediction Audits", "Chat Queries Logs"])
    
    with tab1:
        st.markdown("#### Diagnostic Prediction History")
        try:
            preds_resp = requests.get(f"{BACKEND_URL}/history/predictions")
            if preds_resp.status_code == 200:
                preds_list = preds_resp.json()
                if preds_list:
                    df_preds = pd.DataFrame(preds_list)
                    st.dataframe(df_preds, use_container_width=True)
                else:
                    st.write("No predictions logged yet.")
            else:
                st.write("Error fetching log data from API.")
        except Exception as e:
            st.write(f"API server connection issue: {e}")
            
    with tab2:
        st.markdown("#### Chat Conversation Logs")
        try:
            queries_resp = requests.get(f"{BACKEND_URL}/history/queries")
            if queries_resp.status_code == 200:
                queries_list = queries_resp.json()
                if queries_list:
                    df_queries = pd.DataFrame(queries_list)
                    st.dataframe(df_queries, use_container_width=True)
                else:
                    st.write("No conversational queries logged yet.")
            else:
                st.write("Error fetching chat log data from API.")
        except Exception as e:
            st.write(f"API server connection issue: {e}")
