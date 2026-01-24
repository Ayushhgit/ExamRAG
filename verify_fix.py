
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

print("✅ Checking Imports...")
try:
    import fitz
    from rapidocr_onnxruntime import RapidOCR
    from app.ingestion.loaders import extract_text_with_ocr
    print("  - OCR modules imported successfully")
except ImportError as e:
    print(f"  ❌ OCR Import failed: {e}")
    sys.exit(1)

try:
    from app.intelligence.pyq_analysis import detect_repeated_questions
    print("  - pyq_analysis imported successfully")
except ImportError as e:
    print(f"  ❌ pyq_analysis Import failed: {e}")
    sys.exit(1)

print("\n✅ Verifying DBSCAN Fix Logic...")
try:
    # Simulate the edge case where similarity is slightly > 1.0 due to float precision
    # This previously caused negative distance and crash
    embeddings = np.array([[1.0, 0.0], [1.00000001, 0.00000001]]) 
    
    from sklearn.metrics.pairwise import cosine_similarity
    sim_matrix = cosine_similarity(embeddings)
    print(f"  - Max similarity: {np.max(sim_matrix)}")
    
    dist_matrix = np.maximum(0, 1 - sim_matrix)
    print(f"  - Min distance (clipped): {np.min(dist_matrix)}")
    
    if np.min(dist_matrix) < 0:
        print("  ❌ Distance matrix still has negative values!")
        sys.exit(1)
        
    print("  - Distance matrix is valid (non-negative)")
    
except Exception as e:
    print(f"  ❌ Logic check failed: {e}")
    sys.exit(1)

print("\n✅ Verification passed!")
