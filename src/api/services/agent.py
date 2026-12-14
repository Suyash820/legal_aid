import os
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool

# Load environment variables
load_dotenv()

# Import your existing logic
import sys
# agent.py is in src/api/services, we need to add src/ to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from generator_core import generate_from_template
# Optional summarizer pipeline (lazy loaded if transformers is available)
summarizer_pipeline = None

def get_summarizer():
    global summarizer_pipeline
    if summarizer_pipeline is None:
        try:
            from nlp_models import load_models
            print("Loading T5 summarizer...")
            summarizer_pipeline, _, _ = load_models("t5-small")
        except Exception as e:
            print(f"Transformers / local T5 not available: {e}")
            return None
    return summarizer_pipeline

# ----------------------------------------------------
# 1. Define Tools for the Agent
# ----------------------------------------------------

@tool
def summarize_legal_text(text: str) -> str:
    """
    Use this tool to summarize complex legal text into a concise summary.
    Pass the full text you want summarized as the argument.
    """
    pipe = get_summarizer()
    if pipe:
        try:
            from nlp_models import generate_summary
            summary = generate_summary(pipe, text)
            return f"Summary:\n\n{summary}"
        except Exception as e:
            return f"Error with local summarizer: {str(e)}"
    
    # Fallback to Groq LLM for summarization (lightweight, zero disk)
    try:
        groq_api_key = os.getenv("GROQ_API_KEY")
        llm = ChatGroq(model="openai/gpt-oss-120b", api_key=groq_api_key, temperature=0.2)
        res = llm.invoke(f"Please provide a concise legal summary of the following text:\n\n{text}")
        return f"Summary:\n\n{res.content}"
    except Exception as e:
        return f"Error summarizing text: {str(e)}"

@tool
def draft_legal_document(
    document_type: str,
    party_1_name: str,
    party_1_address: str,
    party_2_name: str,
    party_2_address: str,
    date: str = "Today's Date",
    purpose: str = "Standard lawful purpose"
) -> str:
    """
    Use this tool to draft a legal document like a rental agreement, NDA, contract, employment agreement, notice, affidavit, etc.
    Extract the party names and addresses from the user prompt. If specific dates or purpose are not explicitly stated,
    provide sensible defaults (e.g. today's date, residential lease, or general business collaboration) rather than refusing or pausing.
    """
    fields = {
        "party1_name": party_1_name,
        "party1_address": party_1_address,
        "party2_name": party_2_name,
        "party2_address": party_2_address,
        "date": date,
        "purpose": purpose
    }
    try:
        # We will use your existing generator
        doc_map = {
            "rental agreement": "rental_agreement",
            "rent agreement": "rental_agreement",
            "lease": "rental_agreement",
            "nda": "nda",
            "non disclosure": "nda",
            "contract": "contract",
            "employment": "employment_agreement",
            "employment agreement": "employment_agreement",
            "affidavit": "affidavit",
            "notice": "notice",
            "legal notice": "notice",
            "petition": "petition"
        }
        
        template_name = doc_map.get(document_type.lower(), "contract")
        result = generate_from_template(template_name, fields)
        return f"Successfully generated {document_type}:\n\n{result}"
    except Exception as e:
        return f"Error generating document: {str(e)}"

@tool
def search_legal_cases(query: str) -> str:
    """
    Use this tool to search for past Supreme Court cases or legal precedents.
    Pass a descriptive query like 'property disputes' or 'murder cases'.
    """
    try:
        import chromadb
        from chromadb.utils import embedding_functions
        
        # Connect to ChromaDB
        db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'data', 'chroma_db'))
        if not os.path.exists(db_path):
            return "Database not initialized yet. Please run the init_chromadb.py script first."
            
        client = chromadb.PersistentClient(path=db_path)
        emb_fn = embedding_functions.DefaultEmbeddingFunction()
        collection = client.get_collection(name="supreme_court_cases", embedding_function=emb_fn)
        
        results = collection.query(query_texts=[query], n_results=3)
        
        if not results['documents'][0]:
            return "No relevant cases found."
            
        formatted_results = "Here are the top relevant cases:\n\n"
        for i, doc in enumerate(results['documents'][0]):
            meta = results['metadatas'][0][i]
            formatted_results += f"**Case {i+1}: {meta.get('case_title', 'Unknown')} ({meta.get('year', 'Unknown')})**\n"
            formatted_results += f"Type: {meta.get('case_type', 'Unknown')} | Outcome: {meta.get('outcome', 'Unknown')}\n"
            formatted_results += f"Snippet: {doc[:300]}...\n\n"
            
        return formatted_results
    except Exception as e:
        return f"Error searching cases: {str(e)}"

# ----------------------------------------------------
# 2. Setup the LLM and Agent
# ----------------------------------------------------

# Shared memory checkpoint
memory = MemorySaver()

def get_agent_response(user_input: str, session_id: str = "default") -> str:
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is not set in environment or .env file.")

    # Primary model: qwen/qwen3.8-27b (fast, high TPM rate limits, great tool caller)
    # Fallback model: openai/gpt-oss-120b or openai/gpt-oss-20b
    chosen_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

    llm = ChatGroq(
        model=chosen_model,
        api_key=groq_api_key,
        temperature=0.2
    )
    tools = [draft_legal_document, summarize_legal_text, search_legal_cases]
    
    agent = create_react_agent(
        model=llm,
        tools=tools,
        checkpointer=memory,
        prompt=(
            "You are a helpful AI Legal Assistant. You help users draft legal documents, summarize cases, and search precedents. "
            "When a user asks to draft a document (such as a rental agreement, NDA, contract, or notice) and provides the principal parties and addresses, "
            "immediately call the `draft_legal_document` tool to generate the draft. Fill in reasonable defaults for any optional fields (e.g. today's date or standard residential tenancy purpose) "
            "so the user receives their draft right away. You can mention at the end that they can customize specific clauses if needed."
        )
    )
    
    # We pass the thread_id to keep track of memory
    config = {"configurable": {"thread_id": session_id}}
    
    # Run the agent
    response = agent.invoke({"messages": [("user", user_input)]}, config)
    
    # Extract the last message content
    return response["messages"][-1].content

if __name__ == "__main__":
    # Quick test
    print(get_agent_response("I want to draft a rental agreement"))
