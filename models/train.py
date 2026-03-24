import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder

# Import custom preprocessor
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.preprocessor import TextPreprocessor

def train_and_evaluate():
    print("Loading dataset...")
    csv_path = os.path.join("datasets", "clinical_records.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Clinical dataset not found at {csv_path}. Please run generate_dataset.py first.")
        
    df = pd.read_csv(csv_path)
    
    # 1. Preprocessing
    preprocessor = TextPreprocessor()
    df_clean = preprocessor.preprocess_dataframe(df)
    
    # Validate dataset
    if not preprocessor.validate_dataset(df_clean):
        raise ValueError("Dataset validation failed.")
        
    # Encode Target Labels
    label_encoder = LabelEncoder()
    df_clean["label"] = label_encoder.fit_transform(df_clean["disease_name"])
    
    # Train-test split
    X = df_clean["processed_symptoms"]
    y = df_clean["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Vectorization (TF-IDF)
    print("Vectorizing symptoms...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Define models and grids
    models = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "params": {"C": [1.0]}
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {"n_estimators": [50], "max_depth": [None]}
        },
        "XGBoost": {
            "model": XGBClassifier(random_state=42, eval_metric="mlogloss"),
            "params": {"n_estimators": [50], "max_depth": [5], "learning_rate": [0.1]}
        }
    }
    
    results = {}
    best_models = {}
    
    # Run Grid Search and evaluate for each model
    for name, config in models.items():
        print(f"\nTuning and training {name}...")
        grid = GridSearchCV(config["model"], config["params"], cv=3, scoring="f1_macro", n_jobs=1)
        grid.fit(X_train_vec, y_train)
        
        best_model = grid.best_estimator_
        best_models[name] = best_model
        
        # Predict on test set
        y_pred = best_model.predict(X_test_vec)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
        
        results[name] = {
            "Accuracy": acc,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Best Params": grid.best_params_
        }
        
        print(f"{name} Metrics: Accuracy={acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1-Score={f1:.4f}")
        print(f"Best parameters: {grid.best_params_}")
        
    # 2. Select the best performing model
    best_name = max(results, key=lambda k: results[k]["F1-Score"])
    best_clf = best_models[best_name]
    print(f"\n---> Selected Best Model: {best_name} (F1-Score={results[best_name]['F1-Score']:.4f})")
    
    # Save the best model, vectorizer, and label encoder
    print("Saving model files...")
    os.makedirs("models", exist_ok=True)
    model_payload = {
        "classifier": best_clf,
        "vectorizer": vectorizer,
        "label_encoder": label_encoder,
        "model_name": best_name,
        "metrics": results[best_name]
    }
    joblib.dump(model_payload, os.path.join("models", "disease_classifier.joblib"))
    print("Model payload saved successfully.")
    
    # 3. Performance Visualization
    # Metric comparison chart
    metrics_df = pd.DataFrame(results).T.iloc[:, :4]
    
    plt.figure(figsize=(10, 6))
    ax = metrics_df.plot(kind="bar", figsize=(10, 6))
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join("models", "metrics_comparison.png"))
    plt.close()
    
    # Confusion Matrix for the best model
    y_pred_best = best_clf.predict(X_test_vec)
    cm = confusion_matrix(y_test, y_pred_best)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=90)
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join("models", "confusion_matrix.png"))
    plt.close()
    
    # Write summary metrics to json
    import json
    with open(os.path.join("models", "model_metrics.json"), "w") as f:
        json.dump(results, f, indent=4)
        
    print("Visualizations and metrics report generated successfully.")

if __name__ == "__main__":
    train_and_evaluate()
