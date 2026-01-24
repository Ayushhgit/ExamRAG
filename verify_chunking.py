
import sys
import os
from app.retreival.embeddings import get_embedding_model
from app.retreival.vector_store import load_vector_store

try:
    embedding_model = get_embedding_model()
    vector_store = load_vector_store("vector_store/ml_exam", embedding_model)
    
    # Get all docs
    docs = list(vector_store.docstore._dict.values())
    
    # Filter for PYQs
    pyq_docs = [d for d in docs if d.metadata.get("source_type") == "question_paper"]
    
    if not pyq_docs:
        print("❌ No PYQ documents found in vector store")
        sys.exit(1)
        
    # Check chunk_strategy
    strategies = set(d.metadata.get("chunk_strategy") for d in pyq_docs)
    print(f"✅ Found {len(pyq_docs)} PYQ chunks")
    print(f"✅ Chunk strategies detected: {strategies}")
    
    if "question_paper" in strategies:
        print("✅ Semantic Chunking (question_paper) was applied!")
    else:
        print(f"❌ Semantic Chunking NOT applied. Found: {strategies}")
        
    # Print a sample chunk to see if it looks like a question
    print("\nSample Chunk:")
    print(pyq_docs[0].page_content[:200])

except Exception as e:
    print(f"❌ Verification failed: {e}")
    sys.exit(1)
