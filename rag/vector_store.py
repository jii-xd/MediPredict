import os
import pandas as pd
import numpy as np

# Try importing ChromaDB and SentenceTransformers, otherwise setup fallbacks
try:
    import chromadb
    from chromadb.utils import embedding_functions
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    print("Warning: ChromaDB or dependency not installed. RAG will use TF-IDF fallback vector store.")

class MedicalRAGStore:
    def __init__(self, db_path: str = "database/chroma_db", csv_path: str = "datasets/clinical_records.csv"):
        self.db_path = db_path
        self.csv_path = csv_path
        self.collection_name = "clinical_records"
        self.client = None
        self.collection = None
        self.emb_fn = None
        
        # Fallback fields
        self.df = None
        self.fallback_tfidf = None
        self.fallback_vectors = None
        
        # Initialize
        self._initialize_store()

    def _initialize_store(self):
        # Always load the CSV dataset for fallback or indexing
        if os.path.exists(self.csv_path):
            self.df = pd.read_csv(self.csv_path)
            # Clean missing values
            self.df = self.df.fillna("")
        else:
            print(f"Warning: Clinical records CSV not found at {self.csv_path}.")
            
        if CHROMA_AVAILABLE:
            try:
                os.makedirs(self.db_path, exist_ok=True)
                # Initialize persistent client
                self.client = chromadb.PersistentClient(path=self.db_path)
                
                # Setup Hugging Face embedding function
                self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name="all-MiniLM-L6-v2"
                )
                
                # Get or create collection
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    embedding_function=self.emb_fn
                )
                
                # Index documents if collection is empty and CSV is available
                if self.collection.count() == 0 and self.df is not None:
                    self._index_documents()
                    
                print(f"ChromaDB Vector Store initialized. Collection count: {self.collection.count()}")
                return  # Success
            except Exception as e:
                print(f"ChromaDB initialization failed: {e}. Falling back to TF-IDF retriever.")
                
        # TF-IDF Fallback Setup
        self._setup_fallback_retriever()

    def _index_documents(self):
        print("Indexing clinical records into ChromaDB...")
        documents = []
        metadatas = []
        ids = []
        
        for idx, row in self.df.iterrows():
            # Build unified clinical document text
            doc_text = (
                f"Disease: {row['disease_name']}\n"
                f"Description: {row['disease_description']}\n"
                f"Severity: {row['severity_level']}\n"
                f"Symptoms: {row['symptoms']}\n"
                f"Treatments: {row['recommended_treatments']}\n"
                f"Prevention: {row['preventive_measures']}\n"
                f"Medications: {row['medication_info']}\n"
                f"Doctor Advice: {row['doctor_advice']}"
            )
            documents.append(doc_text)
            
            # Metadata
            metadatas.append({
                "disease": row["disease_name"],
                "severity": row["severity_level"]
            })
            
            ids.append(f"doc_{idx}")
            
        # Add to ChromaDB in batches to prevent payload issues
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            end_idx = min(i + batch_size, len(documents))
            self.collection.add(
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx],
                ids=ids[i:end_idx]
            )
        print(f"Successfully indexed {len(documents)} records into ChromaDB.")

    def _setup_fallback_retriever(self):
        print("Setting up TF-IDF fallback retriever...")
        if self.df is None or self.df.empty:
            print("Fallback retriever cannot be set up: No dataset available.")
            return
            
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.fallback_tfidf = TfidfVectorizer(stop_words='english')
        
        # Prepare text representation for vector indexing
        texts = []
        for _, row in self.df.iterrows():
            texts.append(f"{row['symptoms']} {row['disease_name']} {row['disease_description']}")
            
        self.fallback_vectors = self.fallback_tfidf.fit_transform(texts)
        print("TF-IDF Fallback Retriever loaded successfully.")

    def retrieve(self, query: str, top_k: int = 3) -> list:
        """
        Retrieves top-K similar clinical documents matching the query.
        Returns a list of dicts with keys: 'document', 'metadata', 'distance'.
        """
        # If ChromaDB is initialized and available
        if self.collection is not None:
            try:
                results = self.collection.query(
                    query_texts=[query],
                    n_results=top_k
                )
                
                retrieved = []
                if results and results["documents"] and len(results["documents"][0]) > 0:
                    for i in range(len(results["documents"][0])):
                        doc = results["documents"][0][i]
                        meta = results["metadatas"][0][i] if results["metadatas"] else {}
                        dist = results["distances"][0][i] if results["distances"] else 0.0
                        
                        retrieved.append({
                            "document": doc,
                            "metadata": meta,
                            "distance": round(float(dist), 4)
                        })
                return retrieved
            except Exception as e:
                print(f"ChromaDB query failed: {e}. Switching to fallback.")
                
        # TF-IDF Fallback retrieval
        if self.fallback_tfidf is not None and self.df is not None:
            query_vec = self.fallback_tfidf.transform([query])
            # Compute cosine similarity
            from sklearn.metrics.pairwise import cosine_similarity
            similarities = cosine_similarity(query_vec, self.fallback_vectors).flatten()
            
            # Get top_k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            retrieved = []
            for idx in top_indices:
                row = self.df.iloc[idx]
                doc_text = (
                    f"Disease: {row['disease_name']}\n"
                    f"Description: {row['disease_description']}\n"
                    f"Severity: {row['severity_level']}\n"
                    f"Symptoms: {row['symptoms']}\n"
                    f"Treatments: {row['recommended_treatments']}\n"
                    f"Prevention: {row['preventive_measures']}\n"
                    f"Medications: {row['medication_info']}\n"
                    f"Doctor Advice: {row['doctor_advice']}"
                )
                retrieved.append({
                    "document": doc_text,
                    "metadata": {
                        "disease": row["disease_name"],
                        "severity": row["severity_level"]
                    },
                    # Map cosine similarity to a "distance" metric (1 - similarity)
                    "distance": round(float(1.0 - similarities[idx]), 4)
                })
            return retrieved
            
        return []
        
    def get_similar_cases(self, disease_name: str, top_k: int = 3) -> list:
        """
        Queries records matching a specific disease name.
        """
        if self.df is not None:
            matches = self.df[self.df["disease_name"].str.lower() == disease_name.lower()]
            if not matches.empty:
                sample_size = min(len(matches), top_k)
                sampled = matches.sample(n=sample_size, random_state=42)
                cases = []
                for _, row in sampled.iterrows():
                    cases.append({
                        "disease_name": row["disease_name"],
                        "symptoms": row["symptoms"],
                        "treatments": row["recommended_treatments"],
                        "prevention": row["preventive_measures"],
                        "advice": row["doctor_advice"]
                    })
                return cases
        return []
