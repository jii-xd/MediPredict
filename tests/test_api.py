import os
import pytest
from fastapi.testclient import TestClient
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.app import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "online"
    assert "api_name" in json_data

def test_predict_disease():
    # Test symptom query
    payload = {"symptoms": "fever, body aches, dry cough"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "predicted_disease" in data
    assert "confidence_score" in data
    assert "severity_level" in data
    assert "symptom_contributions" in data
    assert "recommendations" in data
    
    # Assert recommendations schema
    recs = data["recommendations"]
    assert "treatments" in recs
    assert "preventive_measures" in recs
    assert "medications" in recs
    assert "doctor_advice" in recs
    
    # Assert similarity database records
    assert "similar_cases" in data

def test_chat_rag():
    payload = {
        "query": "I have been experiencing a persistent cough for 3 weeks and coughing up blood.",
        "session_id": "test_session_999"
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "response" in data
    assert "retrieved_documents" in data
    
    # Check that response contains disclaimer
    assert "DISCLAIMER" in data["response"]
