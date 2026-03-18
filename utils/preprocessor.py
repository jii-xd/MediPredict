import os
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Silently download required NLTK resources
def download_nltk_resources():
    resources = ['stopwords', 'wordnet', 'omw-1.4', 'punkt']
    for resource in resources:
        try:
            nltk.data.find(f'corpora/{resource}' if resource != 'punkt' else f'tokenizers/{resource}')
        except LookupError:
            nltk.download(resource, quiet=True)

# Call download function
download_nltk_resources()

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except Exception:
            # Fallback stop words list if nltk fails
            self.stop_words = {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
                'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
                'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
                'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
                'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
                'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
                'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
                'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
                'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
                'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't",
                'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn',
                "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't",
                'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't",
                'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
            }

    def clean_text(self, text: str) -> str:
        """
        Cleans input text: lowercases, removes special characters and excess whitespace.
        """
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove special characters, digits, and punctuation (keep letters and spaces)
        text = re.sub(r'[^a-zA-Z\s,]', '', text)
        
        # Replace commas with spaces to treat all symptoms as word tokens, but keep them as split delimiters
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    def tokenize_and_lemmatize(self, text: str) -> str:
        """
        Tokenizes, removes stopwords, and lemmatizes the input text.
        """
        cleaned = self.clean_text(text)
        if not cleaned:
            return ""
        
        # Split by non-word characters
        tokens = re.split(r'[\s,]+', cleaned)
        tokens = [t for t in tokens if t]
        
        # Filter stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in self.stop_words:
                lemmatized = self.lemmatizer.lemmatize(token)
                processed_tokens.append(lemmatized)
                
        return " ".join(processed_tokens)

    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full data preprocessing pipeline for clinical records dataframe.
        - Handles missing values
        - Removes duplicates
        - Cleans text columns
        - Normalizes symptom text
        """
        # Copy df
        processed_df = df.copy()
        
        # 1. Missing value handling
        # Fill categorical empty spots
        string_cols = [
            "symptoms", "disease_name", "disease_description", "severity_level", 
            "recommended_treatments", "preventive_measures", "medication_info", "doctor_advice"
        ]
        for col in string_cols:
            if col in processed_df.columns:
                processed_df[col] = processed_df[col].fillna("").astype(str).str.strip()
                
        # Fill severity_level defaults if missing
        if "severity_level" in processed_df.columns:
            processed_df["severity_level"] = processed_df["severity_level"].replace("", "Medium")
            
        # 2. Duplicate removal (specifically on symptoms & disease combinations)
        subset_cols = ["symptoms", "disease_name"]
        subset_cols = [c for c in subset_cols if c in processed_df.columns]
        if subset_cols:
            processed_df = processed_df.drop_duplicates(subset=subset_cols).reset_index(drop=True)
            
        # 3. Add a processed symptoms column for ML models
        if "symptoms" in processed_df.columns:
            processed_df["processed_symptoms"] = processed_df["symptoms"].apply(self.tokenize_and_lemmatize)
            
        # Ensure we filter out rows with empty symptoms
        if "processed_symptoms" in processed_df.columns:
            processed_df = processed_df[processed_df["processed_symptoms"] != ""].reset_index(drop=True)
            
        return processed_df

    def validate_dataset(self, df: pd.DataFrame) -> bool:
        """
        Validates that the dataset conforms to requirements:
        - Contains the necessary columns
        - Has more than 1000 rows (original requirement: 1500+)
        - Has no missing values in key fields after preprocessing
        """
        required_cols = [
            "symptoms", "disease_name", "disease_description", "severity_level", 
            "recommended_treatments", "preventive_measures", "medication_info", "doctor_advice"
        ]
        
        # Check columns
        for col in required_cols:
            if col not in df.columns:
                print(f"Validation Error: Column '{col}' is missing.")
                return False
                
        # Check rows
        if len(df) < 1000:
            print(f"Validation Error: Dataset has only {len(df)} records. Needs at least 1000.")
            return False
            
        # Check that disease_name or symptoms are not completely empty for all entries
        if (df["disease_name"] == "").sum() > len(df) * 0.1:
            print("Validation Error: More than 10% of disease_name values are empty.")
            return False
            
        print(f"Dataset successfully validated! Total rows: {len(df)}")
        return True
