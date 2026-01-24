
import sys
import os
from langchain_core.documents import Document

# Mock callback manager
class MockCallback:
    def on_retriever_start(self, *args, **kwargs): pass
    def on_retriever_end(self, *args, **kwargs): pass
    def on_retriever_error(self, *args, **kwargs): pass

try:
    from app.retrieval.hybrid import HybridRetriever
    from langchain_community.vectorstores import FAISS
    from langchain_community.retrievers import BM25Retriever
    from app.retreival.embeddings import get_embedding_model

    print("✅ Imports successful")

    # Mock Vector Store
    embedding_model = get_embedding_model()
    docs = [Document(page_content="Machine learning is great", metadata={"id": 1})]
    vector_store = FAISS.from_documents(docs, embedding_model)
    
    # Mock BM25
    bm25 = BM25Retriever.from_documents(docs)
    
    # Init Hybrid
    hybrid = HybridRetriever(
        vector_store=vector_store,
        bm25_retriever=bm25,
        k=1
    )
    print("✅ HybridRetriever initialized")
    
    # Test Retrieval
    results = hybrid.invoke("learning")
    if len(results) > 0:
        print(f"✅ Retrieval worked. Found: {results[0].page_content}")
    else:
        print("❌ Retrieval returned no results")
        sys.exit(1)

except Exception as e:
    print(f"❌ Verification failed: {e}")
    sys.exit(1)
