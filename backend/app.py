import os
import sys
import logging
import uuid
import time
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("backend_app.log")
    ]
)
logger = logging.getLogger("healthcare_backend")

# Import schemas and project layers
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.schemas import PredictRequest, PredictResponse, ChatRequest, ChatResponse, RecommendationDetails
from models.predict import DiseasePredictor
from rag.vector_store import MedicalRAGStore
from database.db_manager import HealthcareDBManager
from utils.security import sanitize_input

# Initialize FastAPI App
app = FastAPI(
    title="AI Healthcare Disease Prediction & RAG System API",
    description="Backend API for symptom-based disease classification and LLM Retrieval-Augmented Generation.",
    version="1.0.0"
)

# Setup Rate Limiter
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize system engines
predictor = DiseasePredictor()
vector_store = MedicalRAGStore()
db_manager = HealthcareDBManager()

# Setup Gemini API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        logger.info("Gemini API Client configured successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize Gemini API client: {e}")
        GEMINI_API_KEY = None
else:
    logger.warning("GEMINI_API_KEY not found in environment variables. Falling back to mock RAG engine.")

# Utility: Call Gemini with retry & backoff
def call_gemini_with_retry(prompt: str, retries: int = 3, delay: float = 2.0) -> str:
    if not GEMINI_API_KEY:
        raise ValueError("Gemini key is missing.")
        
    import google.generativeai as genai
    model_name = "gemini-1.5-flash"
    
    for attempt in range(retries):
        try:
            model = genai.GenerativeModel(
                model_name=model_name,
                generation_config={"temperature": 0.2, "top_p": 0.95}
            )
            response = model.generate_content(prompt)
            if response and response.text:
                return response.text.strip()
            raise ValueError("Empty response received from Gemini.")
        except Exception as e:
            logger.error(f"Gemini API attempt {attempt+1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(delay * (2 ** attempt)) # Exponential backoff
            else:
                raise e

# Mock Response Generator (Fallback when API key is missing)
def generate_mock_rag_response(query: str, retrieved_docs: list, history: list) -> str:
    """
    Generates a structured medical response offline by synthesizing the retrieved context.
    """
    context_summaries = []
    for doc in retrieved_docs:
        doc_text = doc["document"]
        # Extract disease name and symptoms from doc text
        lines = doc_text.split('\n')
        disease = "Condition"
        desc = ""
        treatments = ""
        prevention = ""
        advice = ""
        for line in lines:
            if line.startswith("Disease:"):
                disease = line.replace("Disease:", "").strip()
            elif line.startswith("Description:"):
                desc = line.replace("Description:", "").strip()
            elif line.startswith("Treatments:"):
                treatments = line.replace("Treatments:", "").strip()
            elif line.startswith("Prevention:"):
                prevention = line.replace("Prevention:", "").strip()
            elif line.startswith("Doctor Advice:"):
                advice = line.replace("Doctor Advice:", "").strip()
                
        context_summaries.append(f"Based on clinical files for **{disease}** ({desc}):\n- **Treatments**: {treatments}\n- **Preventive measures**: {prevention}\n- **Doctor's recommendation**: {advice}")
        
    summary_text = "\n\n".join(context_summaries)
    
    response = (
        f"### Healthcare AI Assistant (Offline Mode)\n\n"
        f"Thank you for your query. I processed your request: *\"{query}\"*.\n\n"
        f"Here is what I found in our verified medical database records matching your query:\n\n"
        f"{summary_text}\n\n"
        f"**Lifestyle & General Precaution Suggestions:**\n"
        f"- Ensure adequate hydration and physical rest.\n"
        f"- Monitor your symptoms closely over the next 24-48 hours.\n"
        f"- Avoid self-medicating with non-prescribed pharmaceuticals.\n\n"
        f"> **DISCLAIMER**: This is an AI-generated health suggestion based on similar historical cases and does not substitute for professional medical advice, diagnosis, or treatment. "
        f"Please consult a certified medical practitioner immediately for formal evaluation."
    )
    return response

# Root endpoint
@app.get("/")
def read_root():
    return {
        "status": "online",
        "api_name": "Healthcare Disease Prediction & RAG System",
        "ml_model_loaded": predictor.clf is not None,
        "chromadb_loaded": vector_store.collection is not None,
        "gemini_api_key_configured": GEMINI_API_KEY is not None
    }

# POST /predict - Disease Prediction Endpoint
@app.post("/predict", response_model=PredictResponse)
@limiter.limit("20/minute")
def predict_disease(payload: PredictRequest, request: Request):
    sanitized_symptoms = sanitize_input(payload.symptoms)
    logger.info(f"Received predict request for symptoms: '{sanitized_symptoms}'")
    
    # 1. Clean & Predict
    try:
        prediction_result = predictor.predict(sanitized_symptoms)
        disease_name = prediction_result["predicted_disease"]
        confidence = prediction_result["confidence_score"]
        contributions = prediction_result["symptom_contributions"]
    except Exception as e:
        logger.error(f"Prediction logic failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
        
    # 2. Query similar clinical records from database for context & recommendations
    # Look up detail parameters from the indexed CSV
    description = "No description available."
    severity = "Medium"
    treatments = "Symptomatic care, Rest, Hydration."
    prevention = "General wellness precautions."
    medications = "Consult doctor for medication details."
    advice = "Consult a general physician."
    
    if vector_store.df is not None:
        matches = vector_store.df[vector_store.df["disease_name"].str.lower() == disease_name.lower()]
        if not matches.empty:
            row = matches.iloc[0]
            description = row.get("disease_description", description)
            severity = row.get("severity_level", severity)
            treatments = row.get("recommended_treatments", treatments)
            prevention = row.get("preventive_measures", prevention)
            medications = row.get("medication_info", medications)
            advice = row.get("doctor_advice", advice)
            
    # Retrieve similar cases
    similar_cases = vector_store.get_similar_cases(disease_name, top_k=3)
    
    # 3. Log to SQLite
    # Assign default user_id = 1 (or anonymous) for demo purposes
    db_manager.log_prediction(
        user_id=1,
        symptoms=sanitized_symptoms,
        predicted_disease=disease_name,
        confidence_score=confidence,
        contributions=contributions
    )
    
    response_payload = {
        "predicted_disease": disease_name,
        "confidence_score": confidence,
        "severity_level": severity,
        "description": description,
        "symptom_contributions": contributions,
        "recommendations": {
            "treatments": treatments,
            "preventive_measures": prevention,
            "medications": medications,
            "doctor_advice": advice
        },
        "similar_cases": similar_cases
    }
    
    return response_payload

# POST /chat - RAG Chatbot Endpoint
@app.post("/chat", response_model=ChatResponse)
@limiter.limit("15/minute")
def chat_rag(payload: ChatRequest, request: Request):
    sanitized_query = sanitize_input(payload.query)
    logger.info(f"Received chat query: '{sanitized_query}' with session: {payload.session_id}")
    
    session_id = payload.session_id or str(uuid.uuid4())
    
    # 1. Retrieve similar medical records from Vector DB (ChromaDB/Fallback)
    try:
        retrieved_docs = vector_store.retrieve(sanitized_query, top_k=3)
        context_text = "\n\n".join([f"Case Record:\n{doc['document']}" for doc in retrieved_docs])
    except Exception as e:
        logger.error(f"RAG retrieval failed: {e}")
        retrieved_docs = []
        context_text = "No matching clinical records found in the database."

    # 2. Get chat history from SQL
    history_records = db_manager.get_chat_history(session_id, limit=6)
    history_text = ""
    for r in history_records:
        history_text += f"{r['role'].capitalize()}: {r['message']}\n"
        
    # 3. Call Gemini or Fallback
    if GEMINI_API_KEY:
        prompt = (
            f"You are a medical AI recommendation engine helping a patient. "
            f"Generate context-aware advice based strictly on the retrieved medical records.\n\n"
            f"Retrieved Context:\n"
            f"{context_text}\n\n"
            f"Chat History:\n"
            f"{history_text}\n"
            f"User Query: {sanitized_query}\n\n"
            f"Response Rules:\n"
            f"- Identify possible diseases, explain them, provide treatment/lifestyle/medication details and precautions from the context.\n"
            f"- Be clear, empathetic, and organized with markdown bullet points.\n"
            f"- Maintain HIPAA compliance (do not ask for private names, do not assume details).\n"
            f"- Include a mandatory final block: 'DISCLAIMER: This is an AI-generated health recommendation. Please consult a qualified doctor for actual medical diagnosis and treatment planning.'\n"
            f"AI Response:"
        )
        try:
            response_text = call_gemini_with_retry(prompt)
        except Exception as e:
            logger.error(f"Gemini call failed. Using mock generator: {e}")
            response_text = generate_mock_rag_response(sanitized_query, retrieved_docs, history_records)
    else:
        # No Gemini API Key
        response_text = generate_mock_rag_response(sanitized_query, retrieved_docs, history_records)
        
    # 4. Save to history
    db_manager.add_chat_message(session_id, "user", sanitized_query)
    db_manager.add_chat_message(session_id, "assistant", response_text)
    
    # 5. Log Query
    db_manager.log_query(user_id=1, query_text=sanitized_query, response_text=response_text)
    
    return {
        "response": response_text,
        "retrieved_documents": retrieved_docs
    }

# GET /history/predictions - Fetch prediction logs
@app.get("/history/predictions")
def get_predictions_history():
    return db_manager.get_prediction_history(limit=50)

# GET /history/queries - Fetch chat queries
@app.get("/history/queries")
def get_queries_history():
    return db_manager.get_query_logs(limit=50)
