import os
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

def init_chroma_db():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = os.path.join(base_dir, "src", "data", "processed", "legal_simplified_summary.csv")
    db_path = os.path.join(base_dir, "data", "chroma_db")
    
    print(f"Reading dataset from: {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
        
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} records from CSV.")
    
    os.makedirs(db_path, exist_ok=True)
    print(f"Initializing Persistent ChromaDB client at: {db_path}")
    
    client = chromadb.PersistentClient(path=db_path)
    emb_fn = embedding_functions.DefaultEmbeddingFunction()
    
    # Create or get collection
    collection = client.get_or_create_collection(
        name="supreme_court_cases",
        embedding_function=emb_fn,
        metadata={"description": "Supreme Court cases and precedent summaries"}
    )
    
    documents = []
    metadatas = []
    ids = []
    
    for idx, row in df.iterrows():
        case_id = str(row.get("case_id") or f"case_{idx}")
        case_title = str(row.get("case_title") or "Unknown Title")
        date_val = str(row.get("date") or "")
        case_type = str(row.get("case_type") or "General")
        outcome = str(row.get("outcome") or "N/A")
        
        # Build text to embed: combination of title, summary, key facts
        summary = str(row.get("summary") or row.get("summary_text") or "")
        simplified = str(row.get("simplified_text") or "")
        keywords = str(row.get("keywords") or "")
        
        content = f"Case Title: {case_title}\n"
        if date_val:
            content += f"Date: {date_val}\n"
        if case_type:
            content += f"Case Type: {case_type}\n"
        if outcome:
            content += f"Outcome: {outcome}\n"
        if keywords:
            content += f"Keywords: {keywords}\n"
        
        body_text = summary if len(summary.strip()) > 50 else simplified
        if not body_text:
            body_text = str(row.get("text") or "")[:2000]
            
        content += f"\nSummary / Facts:\n{body_text[:3000]}"
        
        documents.append(content)
        metadatas.append({
            "case_id": case_id,
            "case_title": case_title,
            "date": date_val,
            "case_type": case_type,
            "outcome": outcome
        })
        ids.append(f"doc_{idx}_{case_id}")
        
    print(f"Adding {len(documents)} documents to 'supreme_court_cases' collection...")
    # Add in batches if necessary, here 30 docs can be added directly
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )
    
    print(f"Successfully indexed {collection.count()} cases into ChromaDB!")
    
    # Test query
    test_query = "property dispute and contract violation"
    print(f"\nRunning test query: '{test_query}'")
    results = collection.query(query_texts=[test_query], n_results=2)
    for i, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        print(f"--- Top Result {i+1}: {meta.get('case_title')} (Type: {meta.get('case_type')}) ---")
        print(doc[:250] + "...\n")

if __name__ == "__main__":
    init_chroma_db()
