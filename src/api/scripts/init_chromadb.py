import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
import os
import sys

def init_chroma():
    # Setup paths
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    data_file = os.path.join(base_dir, "data", "processed", "legal_dataset_enriched.csv")
    db_path = os.path.join(base_dir, "data", "chroma_db")
    
    print(f"Loading data from {data_file}...")
    if not os.path.exists(data_file):
        print(f"Dataset not found at {data_file}. Please run the pipeline first.")
        return

    df = pd.read_csv(data_file)
    
    print(f"Initializing ChromaDB at {db_path}...")
    os.makedirs(db_path, exist_ok=True)
    
    # Initialize persistent client
    client = chromadb.PersistentClient(path=db_path)
    
    # We will use the default MiniLM-L6-v2 embedding function for local execution
    emb_fn = embedding_functions.DefaultEmbeddingFunction()
    
    # Create or get the collection
    collection = client.get_or_create_collection(
        name="supreme_court_cases", 
        embedding_function=emb_fn
    )
    
    # We will add documents in batches
    batch_size = 100
    docs = []
    metadatas = []
    ids = []
    
    print("Preparing documents for indexing...")
    for idx, row in df.iterrows():
        # Clean null values
        text = str(row.get("judgment_text", ""))
        if len(text.strip()) < 50:
            continue
            
        case_title = str(row.get("case_title", "Unknown Case"))
        case_type = str(row.get("case_type", "Unknown"))
        year = str(row.get("year", "Unknown"))
        outcome = str(row.get("outcome", "Unknown"))
        
        # In a real app we'd chunk this text properly if it's very long
        # For simplicity, we just truncate to roughly 1000 words if needed, 
        # or store the whole text. The embedding model has token limits (MiniLM max 256 tokens).
        # A proper implementation would use LangChain's RecursiveCharacterTextSplitter.
        # We will just take the first 1500 chars to represent the "summary/facts" of the case.
        chunk = text[:1500]
        
        docs.append(chunk)
        metadatas.append({
            "case_title": case_title,
            "case_type": case_type,
            "year": year,
            "outcome": outcome,
            "source": str(row.get("file_name", ""))
        })
        ids.append(f"case_{idx}")
        
    print(f"Adding {len(docs)} documents to ChromaDB...")
    
    # Add in batches to avoid overwhelming memory
    for i in range(0, len(docs), batch_size):
        end_idx = min(i + batch_size, len(docs))
        print(f"Adding batch {i} to {end_idx}...")
        collection.add(
            documents=docs[i:end_idx],
            metadatas=metadatas[i:end_idx],
            ids=ids[i:end_idx]
        )
        
    print("✅ ChromaDB initialization complete!")
    
if __name__ == "__main__":
    init_chroma()
