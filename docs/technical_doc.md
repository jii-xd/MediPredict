# Technical Documentation - AI Healthcare Diagnostic & RAG System

This document outlines the detailed system architecture, algorithms, vector storage, model evaluations, and APIs designed for the **AI-Powered Healthcare Disease Prediction & RAG System**.

---

## 1. System Architecture

The project features a decoupled, multi-tiered architecture that bridges traditional supervised machine learning and modern generative AI.

```mermaid
graph TD
    User([User Symptoms Query]) --> Streamlit[Streamlit Frontend]
    Streamlit -->|HTTP POST /predict| FastAPI[FastAPI Backend]
    Streamlit -->|HTTP POST /chat| FastAPI
    
    subgraph FastAPI Core Service
        FastAPI --> Preprocessor[Text Preprocessor NLTK]
        Preprocessor --> Classifier[ML Disease Classifier]
        Preprocessor --> RAG[RAG Vector Retriever]
        
        Classifier -->|Predict Disease & Confidence| Explainability[LOO Symptom Importance]
        
        RAG -->|Similarity Query| Chroma[ChromaDB Vector Store]
        Chroma -->|Top-K Records Context| GeminiContext[Gemini Pro Prompt Grounding]
        
        GeminiContext -->|API Call| Gemini[Google Gemini LLM Engine]
        
        FastAPI --> SQLManager[SQLite Database Manager]
    end
    
    SQLManager -->|Audit Logging| DB[(SQLite Database)]
    Gemini -->|Structured Medical Summary| Streamlit
    Explainability -->|SHAP-like Plotly Weights| Streamlit
```

### Component Details
1. **Frontend (Streamlit)**: Serves a modern, interactive dashboard with state preservation, visual indicators for clinical severity, Plotly explainability charts, search interfaces, and a conversation history log.
2. **Backend (FastAPI)**: Serves endpoints for inference and RAG chat. Employs security measures like SlowAPI rate-limiting, CORS, input sanitization, and structured logs.
3. **Data Preprocessor**: A unified pipeline utilizing NLTK. Tokenizes, lowercases, cleans punctuation, filters stopwords, and lemmatizes symptoms for consistent embedding and prediction vectors.
4. **Disease Classifier**: Pre-trained supervised classifier trained on 1500+ records. Infers possible disease and computes confidence.
5. **Explainability Engine**: Computes local feature attribution for symptoms using a model-agnostic **Leave-One-Out (LOO)** probability strategy.
6. **Vector DB (ChromaDB)**: Houses semantic representations of clinical records using the `all-MiniLM-L6-v2` Sentence Transformer.
7. **Generative LLM (Gemini Pro)**: Synthesizes context-grounded recommendations using advanced prompts and a reliable fallback framework when the API key is not present.
8. **Relational DB (SQLite)**: Operates as an audit trail ledger, tracking user history, diagnostic records, and conversation logs.

---

## 2. Machine Learning Pipeline

### Data Preprocessing
- **Handling Missing Values**: Cleans column entries and fills missing properties.
- **Duplicate Removal**: Drops duplicates based on symptoms + disease combinations to prevent train-test leakage.
- **Lemmatization & Cleaning**: Converts phrases like *"I am coughing and shivering"* to *"cough shiver"* using NLTK WordNet lemmatizer.

### Model Training & Evaluation
The training pipeline (`models/train.py`) fits a TF-IDF vectorizer and tests three distinct classifiers:
1. **Logistic Regression**: Linear baseline with L2 regularization.
2. **Random Forest**: Ensemble of decision trees.
3. **XGBoost**: Gradient-boosted decision trees.

Cross-validation with Grid Search determines the optimal parameters. The model with the highest **macro F1-Score** is selected and saved to disk.

### Local Explainability (LOO Strategy)
Rather than executing a computationally heavy external SHAP package on production servers, the system uses a local **Leave-One-Out (LOO)** feature attribution method:
1. An input query's symptoms are parsed into tokens $\{t_1, t_2, \dots, t_n\}$.
2. The predicted probability for the target disease class is computed: $P_{base}$.
3. For each token $t_i$, the symptom is omitted, and the model predicts a reduced probability: $P_{-i}$.
4. The symptom weight is $W_i = \max(0, P_{base} - P_{-i})$. Weights are normalized to sum to $1.0$.

---

## 3. RAG Architecture

### Vector Database Store
- **Model**: `all-MiniLM-L6-v2` produces dense 384-dimensional semantic vectors.
- **Data Chunking**: Individual clinical records are mapped into structured text chunks representing symptoms, treatment plans, precautions, and advisory tips.
- **Top-K Search**: Performs cosine distance search on the query vector.
- **Offline Fallback**: Uses a TF-IDF cosine similarity search engine to retrieve documents if the network or ChromaDB client encounters initialization errors.

---

## 4. Database Schema

The SQLite schema tracks all diagnostic history and user chat records:

```sql
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    symptoms TEXT NOT NULL,
    predicted_disease TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    contributions_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    query_text TEXT NOT NULL,
    response_text TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

---

## 5. Security & Best Practices

1. **Rate Limiting**: Integrated `SlowAPI` limiters prevent DDoS attacks on endpoint predictions and chat.
2. **Environment Isolation**: API credentials and host urls are separated into `.env` configurations.
3. **HIPAA-Inspired Audit Logging**: Complete log trails record classification outputs and user queries without storing personally identifiable information (PII).
4. **Strict Safety Disclaimers**: Every AI-generated recommendation includes standard medical disclaimers advising professional consultation.
