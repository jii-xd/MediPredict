from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional

class PredictRequest(BaseModel):
    symptoms: str = Field(..., example="fever, headache, cough")

class RecommendationDetails(BaseModel):
    treatments: str
    preventive_measures: str
    medications: str
    doctor_advice: str

class PredictResponse(BaseModel):
    predicted_disease: str
    confidence_score: float
    severity_level: str
    description: str
    symptom_contributions: Dict[str, float]
    recommendations: RecommendationDetails
    similar_cases: List[Dict[str, Any]]

class ChatRequest(BaseModel):
    query: str = Field(..., example="I have fever and body pain")
    session_id: Optional[str] = Field(None, example="session_123")

class ChatResponse(BaseModel):
    response: str
    retrieved_documents: List[Dict[str, Any]]
