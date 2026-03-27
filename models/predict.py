import os
import joblib
import numpy as np
import pandas as pd
import sys

# Import custom preprocessor
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.preprocessor import TextPreprocessor

class DiseasePredictor:
    def __init__(self, model_dir: str = "models"):
        self.model_path = os.path.join(model_dir, "disease_classifier.joblib")
        self.preprocessor = TextPreprocessor()
        self.pipeline = None
        self.clf = None
        self.vectorizer = None
        self.label_encoder = None
        self.model_name = ""
        self._load_model()
        
    def _load_model(self):
        if not os.path.exists(self.model_path):
            print(f"Warning: Model not found at {self.model_path}. Please train the model first.")
            return
            
        payload = joblib.load(self.model_path)
        self.clf = payload["classifier"]
        self.vectorizer = payload["vectorizer"]
        self.label_encoder = payload["label_encoder"]
        self.model_name = payload.get("model_name", "Unknown")
        print(f"Loaded {self.model_name} model from {self.model_path}.")

    def predict(self, symptoms_text: str):
        """
        Predicts disease and provides probability, confidence score, and symptom explainability.
        """
        if self.clf is None or self.vectorizer is None or self.label_encoder is None:
            # Return dummy output if model is not trained yet
            return self._get_fallback_prediction(symptoms_text)
            
        # 1. Preprocess input symptoms
        processed = self.preprocessor.tokenize_and_lemmatize(symptoms_text)
        if not processed:
            return {
                "predicted_disease": "Unknown",
                "confidence_score": 0.0,
                "symptom_contributions": {},
                "explanation": "No symptoms identified."
            }
            
        # 2. Vectorize
        features = self.vectorizer.transform([processed])
        
        # 3. Predict disease class and probabilities
        class_idx = self.clf.predict(features)[0]
        disease_name = self.label_encoder.classes_[class_idx]
        
        probabilities = self.clf.predict_proba(features)[0]
        confidence = float(probabilities[class_idx])
        
        # 4. Explainability (Model-Agnostic Leave-One-Out Feature Importance)
        contributions = self._explain_prediction_loo(processed, class_idx)
        
        return {
            "predicted_disease": disease_name,
            "confidence_score": round(confidence, 4),
            "symptom_contributions": contributions,
            "explanation": f"The model predicted {disease_name} with {confidence*100:.1f}% confidence."
        }

    def _explain_prediction_loo(self, processed_text: str, target_class_idx: int) -> dict:
        """
        Computes symptom feature importance via Leave-One-Out (LOO) strategy on token list.
        """
        tokens = processed_text.split()
        if len(tokens) <= 1:
            # If only one symptom token, it takes 100% of the prediction contribution
            if tokens:
                return {tokens[0]: 1.0}
            return {}
            
        # Calculate baseline probability for target class
        base_features = self.vectorizer.transform([processed_text])
        base_prob = self.clf.predict_proba(base_features)[0][target_class_idx]
        
        contributions = {}
        total_impact = 0.0
        
        for token in set(tokens):
            # Create sub-query with this token removed
            reduced_tokens = [t for t in tokens if t != token]
            reduced_text = " ".join(reduced_tokens)
            
            if not reduced_text:
                reduced_prob = 0.0
            else:
                reduced_features = self.vectorizer.transform([reduced_text])
                reduced_prob = self.clf.predict_proba(reduced_features)[0][target_class_idx]
                
            # Impact is the drop in probability when this symptom token is removed
            impact = max(0.0, base_prob - reduced_prob)
            contributions[token] = float(impact)
            total_impact += impact
            
        # Normalize contributions to sum to 1.0 (if total_impact > 0)
        if total_impact > 0:
            for k in contributions:
                contributions[k] = round(contributions[k] / total_impact, 4)
        else:
            # Distribute equally
            val = round(1.0 / len(contributions), 4)
            for k in contributions:
                contributions[k] = val
                
        # Sort contributions in descending order
        sorted_contributions = dict(sorted(contributions.items(), key=lambda item: item[1], reverse=True))
        return sorted_contributions

    def _get_fallback_prediction(self, symptoms_text: str) -> dict:
        """
        Fallback simple word matcher if ML model isn't trained yet.
        """
        cleaned = symptoms_text.lower()
        
        # Simple heuristics
        rules = {
            "fever": ("Influenza (Flu)", 0.65, {"fever": 0.7, "cough": 0.3}),
            "cough": ("COVID-19", 0.60, {"cough": 0.6, "fever": 0.4}),
            "thirst": ("Diabetes (Type 2)", 0.70, {"thirst": 0.8, "urination": 0.2}),
            "chills": ("Malaria", 0.75, {"chills": 0.6, "fever": 0.4}),
            "wheezing": ("Asthma", 0.80, {"wheezing": 0.7, "cough": 0.3}),
            "headache": ("Migraine", 0.70, {"headache": 0.8, "nausea": 0.2}),
            "diarrhea": ("Gastroenteritis (Food Poisoning)", 0.75, {"diarrhea": 0.7, "vomiting": 0.3}),
            "sadness": ("Depression", 0.80, {"sadness": 0.9}),
            "burning": ("Urinary Tract Infection (UTI)", 0.85, {"burning": 0.8, "urge": 0.2}),
            "appendix": ("Appendicitis", 0.90, {"pain": 0.7, "nausea": 0.3}),
            "joint": ("Rheumatoid Arthritis", 0.80, {"joint": 0.8, "pain": 0.2}),
            "weight loss": ("Hyperthyroidism", 0.70, {"weight loss": 0.7, "heartbeat": 0.3}),
            "sneezing": ("Allergy (Allergic Rhinitis)", 0.75, {"sneezing": 0.8, "runny nose": 0.2})
        }
        
        for keyword, (disease, conf, contrib) in rules.items():
            if keyword in cleaned:
                return {
                    "predicted_disease": disease,
                    "confidence_score": conf,
                    "symptom_contributions": contrib,
                    "explanation": f"Fallback rule-based prediction matched keyword '{keyword}'."
                }
                
        return {
            "predicted_disease": "Influenza (Flu)",
            "confidence_score": 0.40,
            "symptom_contributions": {"symptom": 1.0},
            "explanation": "Default fallback disease matched."
        }
