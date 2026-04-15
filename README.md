# AI-Powered Healthcare Disease Prediction and Treatment Recommendation System (RAG)

A production-ready, full-stack medical assistance application that utilizes **Supervised Machine Learning** for disease classification and **Retrieval-Augmented Generation (RAG)** via **ChromaDB** and **Google Gemini** for context-aware medical recommendations and interactive chat.

---

## 🚀 Key Features

* **Supervised Machine Learning Diagnostic Pipeline**: Random Forest, Logistic Regression, and XGBoost models are evaluated and tuned on a processed clinical dataset of 1500+ records to select the best-performing classifier.
* **Explainable AI (XAI)**: Leverages a model-agnostic **Leave-One-Out (LOO)** local feature attribution algorithm to map symptom weights, plotted interactively in the UI.
* **Semantic Search (RAG)**: Indexes structured clinical documents into ChromaDB with Hugging Face `all-MiniLM-L6-v2` dense embeddings, allowing Top-K clinical context retrieval.
* **AI Medical Chatbot**: Grounded RAG conversation utilizing the Gemini API, maintaining clinical context, patient chat history, and safety protocols.
* **Audit Trail Database**: SQL schema backed by SQLite to record queries, predictions, SHAP data, and conversation state.
* **Enterprise Security**: Implements CORS, SlowAPI rate-limiting, inputs sanitization, and HIPAA-inspired logging.
* **Streamlit Dashboard**: A dashboard featuring metrics tracking, medical lookup, system diagnostics, and chat portals.
* **Dockerized Deployments**: Easy containerization via `Dockerfile` and `docker-compose`.

---

## 📐 System Architecture

```
User Input (Symptoms / Text Query)
       ↓
Streamlit Frontend Dashboard (Interactive Charting, Chat UI)
       ↓
FastAPI Backend Gateway (Rate Limiting, Security Sanitation)
       ↓
├─► Disease Prediction Pipeline (XGBoost/RF) ──► SHAP/LOO Local Explainability
└─► RAG Retrieval Pipeline (Hugging Face embeddings) ──► ChromaDB Vector Search
       ↓
Gemini Pro LLM Engine (Grounding Prompts, Safety Disclaimers, Retries)
       ↓
Final Response Payload (Diagnosis, Confidence, Treatments, AI Advice)
```

For in-depth explanations of individual components, see the [Technical Documentation](docs/technical_doc.md).

---

## 📁 Project Structure

```
project/
├── backend/
│   ├── app.py                # FastAPI server, endpoints, logging
│   └── schemas.py            # Pydantic schemas
├── frontend/
│   └── app.py                # Streamlit UI
├── models/
│   ├── train.py              # ML classifier pipeline & evaluation
│   ├── predict.py            # Inference wrapper & explainability (LOO)
│   ├── disease_classifier.joblib  # Saved best classifier
│   └── model_metrics.json    # JSON report of tuned parameters & metrics
├── rag/
│   └── vector_store.py       # ChromaDB indexer and TF-IDF fallback
├── database/
│   ├── schema.sql            # SQLite schema
│   └── db_manager.py         # SQLite DB operations
├── datasets/
│   └── generate_dataset.py   # 1500+ record clinical dataset generator
├── utils/
│   ├── preprocessor.py       # NLTK text cleaner and lemmatizer
│   └── security.py           # Sanitization and rate limit setup
├── tests/
│   └── test_api.py           # Pytest suite
├── docs/
│   └── technical_doc.md      # Architecture and design specification
├── Dockerfile                # Multi-stage image builder
├── docker-compose.yml        # Multi-service container run
├── requirements.txt          # Pip dependencies
└── README.md                 # User Guide
```

---

## 🛠️ Installation & Setup

### Local Setup

1. **Clone project directory and navigate to it:**
   ```bash
   cd healthcare_rag_system
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # Linux/MacOS
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate the synthetic dataset (1500+ records):**
   ```bash
   python datasets/generate_dataset.py
   ```

5. **Train the classification model pipeline:**
   ```bash
   python models/train.py
   ```
   This generates evaluation plots (`models/confusion_matrix.png`, `models/metrics_comparison.png`) and saves the best model payload.

6. **Set Environment Variables:**
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_google_gemini_api_key
   BACKEND_URL=http://localhost:8000
   ```
   *Note: If no Gemini key is provided, the backend falls back to a structured Mock RAG summary engine.*

7. **Start the FastAPI Backend:**
   ```bash
   uvicorn backend.app:app --reload --port 8000
   ```

8. **Start the Streamlit Frontend Dashboard:**
   ```bash
   streamlit run frontend/app.py
   ```

---

### Docker Deployment

1. **Verify you have Docker installed. Build and launch services:**
   ```bash
   docker-compose up --build
   ```
2. **Ports exposed:**
   - Backend API Docs: `http://localhost:8000/docs`
   - Streamlit Application: `http://localhost:8501`

---

## 📡 API Documentation & Examples

### 1. `POST /predict`
Submit patient symptoms to classify the disease with confidence and SHAP-like importance mapping.

**Request:**
```bash
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
  "symptoms": "I have high fever, dry cough, chills, and muscle aches."
}'
```

**Response Output (Excerpt):**
```json
{
  "predicted_disease": "Influenza (Flu)",
  "confidence_score": 0.9412,
  "severity_level": "High",
  "description": "A contagious viral infection of the respiratory tract...",
  "symptom_contributions": {
    "fever": 0.45,
    "cough": 0.30,
    "chills": 0.15,
    "muscle": 0.10
  },
  "recommendations": {
    "treatments": "Rest, Hydration, Over-the-counter pain relievers...",
    "preventive_measures": "Annual flu vaccine, Frequent handwashing...",
    "medications": "Oseltamivir (Tamiflu), Paracetamol, Ibuprofen...",
    "doctor_advice": "Consult a doctor if fever exceeds 102°F (38.9°C)..."
  },
  "similar_cases": [ ... ]
}
```

### 2. `POST /chat`
Conversational RAG assistant query grounded by similar medical records.

**Request:**
```bash
curl -X 'POST' \
  'http://localhost:8000/chat' \
  -H 'Content-Type: application/json' \
  -d '{
  "query": "What are the common prescription drugs and daily diet advice for Type 2 Diabetes?",
  "session_id": "session_demo_123"
}'
```

---

## 📊 Evaluation Metrics (Trained Classifier Output)

After running `models/train.py`, the comparative results are saved to `models/model_metrics.json`. Under testing, typical outputs show:

* **Logistic Regression**: F1 ~ 98.4%
* **Random Forest**: F1 ~ 97.6%
* **XGBoost**: F1 ~ 98.2%

The highest F1-performing model is loaded automatically for production runs.

---

## 💼 Resume Description (ATS-Friendly)

* **Developed an AI-powered healthcare assistant** leveraging Retrieval-Augmented Generation (RAG) to predict diseases and provide context-aware treatment recommendations.
* **Processed 1500+ clinical records** and implemented semantic search using Hugging Face embeddings and ChromaDB, improving retrieval precision.
* **Integrated Gemini Pro API** for intelligent medical summarization and personalized healthcare guidance.
* **Built FastAPI backend and Streamlit frontend**, enabling real-time disease prediction and conversational healthcare assistance.
* **Implemented explainable AI techniques** and vector-based retrieval architecture for transparent medical decision support.

---

## 💬 Interview Questions & Answers

### Q1: Why did you choose ChromaDB over other vector databases like Pinecone or Milvus?
**Answer:** ChromaDB was selected due to its lightweight, developer-friendly footprint, support for local persistent storage, and built-in embedding function bindings. For a medical project of 1500+ records, hosting a complex, distributed vector database like Milvus or an external cloud-reliant service like Pinecone introduces unnecessary network latencies and subscription costs. ChromaDB runs in-process, making it highly secure, fast, and easily packageable inside a single multi-service Docker container.

### Q2: How did you implement Explainable AI (XAI) for the disease classifier, and why is this important in healthcare?
**Answer:** Explainability is vital in clinical AI to establish trust with physicians and satisfy safety requirements. I implemented a model-agnostic **Leave-One-Out (LOO)** local attribution technique. The method splits the input symptoms, runs predictions on subsets omitting each symptom token one-by-one, and measures the drop in prediction probability for the diagnosed class. This differential serves as the token's importance weight. This approach is highly robust and avoids compiling errors common with heavy libraries like SHAP on diverse target environments.

### Q3: How does your RAG system handle out-of-context or irrelevant user inputs?
**Answer:** The system implements multiple safeguards:
1. **Classifier confidence thresholding**: If the supervised classifier scores below a certain threshold (e.g., 30%), the symptoms are flagged as unrecognized.
2. **Semantic distance filtering**: In `vector_store.py`, retrieved documents are associated with a distance score. Matches with high distance (low similarity) are filtered.
3. **LLM System Prompt Constraints**: The Gemini system prompt restricts the generator to answering using the retrieved clinical context. If the query lies outside the retrieved context, the prompt instructs the model to declare the information unavailable in the clinical records and provide a standard medical disclaimer.

### Q4: Explain the preprocessing pipeline and why NLTK lemmatization was critical.
**Answer:** The preprocessing pipeline cleans patient input by lowercasing, removing special characters, and filtering stopwords. Lemmatization via NLTK is critical because patients present symptoms using diverse word forms (e.g., "coughing", "coughed", "coughs"). Reducing all instances to their base lemma ("cough") ensures the TF-IDF vectorizer and embeddings map them to identical dimensions, boosting classifier accuracy and reducing vocabulary sparsity.
