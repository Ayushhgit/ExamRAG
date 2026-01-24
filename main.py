from app.routing.router import route_query
from app.retreival.embeddings import get_embedding_model
from app.retreival.vector_store import load_vector_store, get_retriever
from app.retreival.semantics import retrieve_documents

from app.context.builder import build_exam_context
from app.llm.chains import auto_route_query
from dotenv import load_dotenv
from app.intelligence.pyq_analysis import (
    detect_repeated_questions,
    get_high_frequency_topics
)
import numpy as np

load_dotenv()
# --------------------------------------------------
# Load vector store & Hybrid Search
# --------------------------------------------------
embedding_model = get_embedding_model()
vector_store = load_vector_store("vector_store/ml_exam", embedding_model)

# Initialize Hybrid Search
from langchain_community.retrievers import BM25Retriever
from app.retrieval.hybrid import HybridRetriever

# We need raw documents for BM25
# In production, cache this. For now, pull from vector store.
all_docs = list(vector_store.docstore._dict.values())
bm25_retriever = BM25Retriever.from_documents(all_docs)

# Create Hybrid Retriever
retriever = HybridRetriever(
    vector_store=vector_store,
    bm25_retriever=bm25_retriever,
    k=15,
    alpha=0.6 # Slightly favor semantic search
)

# --------------------------------------------------
# USER QUERY
# --------------------------------------------------
query = input("❓ Ask your exam question: ")

# --------------------------------------------------
# ROUTING
# --------------------------------------------------
route = route_query(query)
print(f"\n🧭 Routed to: {route}")

# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------
retrieved_docs = retrieve_documents(
    query=query,
    retriever=retriever,
    filters=None
)

# --------------------------------------------------
# CONTEXT BUILDING
# --------------------------------------------------
# INTELLIGENCE (ONLY IF EXAM ANALYSIS)
# --------------------------------------------------
topic_stats = None
pyq_patterns = None

if route == "exam_analysis":
    print("REACHED EXAM ANALYSIS")
    
    # 1. Load ALL documents from vector store (bypass retriever)
    print("🔥 Loading all documents from vector store...")
    all_docs = list(vector_store.docstore._dict.values())
    
    # 2. Compute embeddings for ALL docs (for global pattern detection)
    print(f"🧮 Computing embeddings for {len(all_docs)} documents...")
    doc_embeddings = embedding_model.embed_documents(
        [doc.page_content for doc in all_docs]
    )
    
    # 3. Detect repeated questions globally
    pyq_patterns = detect_repeated_questions(
        docs=all_docs,
        embeddings=np.array(doc_embeddings)
    )
    
    # 4. Convert patterns -> topic stats
    topic_stats = get_high_frequency_topics(pyq_patterns)

# --------------------------------------------------
# CONTEXT BUILDING
# --------------------------------------------------
context = build_exam_context(
    retrieved_docs=retrieved_docs,
    topic_stats=topic_stats,
    pyq_patterns=pyq_patterns
)

# --------------------------------------------------
# RESPONSE FORMATTING
# --------------------------------------------------
def format_response(response_type: str, result: dict):
    """Format the output for human readability."""
    if response_type == "exam_analysis":
        print(f"\n🎓 EXAM ANALYSIS REPORT (Confidence: {result.get('confidence_score', 0)*100:.0f}%)")
        print("=" * 60)
        
        print("\n🔥 HIGH PRIORITY TOPICS:")
        for topic in result.get("high_priority_topics", []):
            print(f"  • {topic}")
            
        print("\n🔮 PREDICTED QUESTIONS:")
        for i, q in enumerate(result.get("predicted_questions", []), 1):
            difficulty_icon = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}.get(q['difficulty'], "⚪")
            print(f"\n{i}. {q['question']}")
            print(f"   {difficulty_icon} {q['difficulty'].upper()} | 📚 {q['topic']}")
            print(f"   💡 Reasoning: {q['reasoning']}")
            if q.get('similar_years'):
                print(f"   📅 Similar to: {', '.join(map(str, q['similar_years']))}")

        print("\n✨ EXAM TIPS:")
        for tip in result.get("exam_tips", []):
            print(f"  👉 {tip}")
            
    else:
        # Fallback for other types
        import json
        print(json.dumps(result, indent=2))

# --------------------------------------------------
# LLM REASONING
# --------------------------------------------------
response = auto_route_query(context, query)

print("\n🧠 RESPONSE TYPE:", response["type"])
print("\n📘 RESULT:\n")

format_response(response["type"], response["result"])
