import json
import os
import datetime
from sentence_transformers import SentenceTransformer, util

# Load the lightweight local embedding model
print("Loading semantic model (all-MiniLM-L6-v2)...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Define target anchor text based on "What they absolutely need"
JD_TARGET_TEXT = """
Production experience with embeddings-based retrieval systems sentence-transformers, vector databases, 
hybrid search infrastructure Pinecone, Weaviate, Qdrant, Milvus, FAISS, Elasticsearch. 
Strong Python code quality. Experience designing evaluation frameworks for ranking systems NDCG, MRR, MAP.
Building end-to-end ranking, search, or recommendation systems to real users at product companies. NLP text retrieval.
"""
JD_EMBEDDING = model.encode(JD_TARGET_TEXT, convert_to_tensor=True)

# List of explicitly banned service-based companies from the JD
SERVICE_COMPANIES = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"}

def evaluate_candidate(candidate_raw):
    """
    Applies the custom hackathon logic to compute a robust, multi-layered score.
    """
    profile = candidate_raw.get("profile", {})
    history = candidate_raw.get("career_history", []) or []
    signals = candidate_raw.get("redrob_signals", {})
    skills_list = [s.get("name", "").lower() for s in candidate_raw.get("skills", [])]
    
    # --- 1. HARD FILTER: Check Service Company Rule ---
    companies_worked_at = [str(job.get("company", "")).lower() for job in history if job.get("company")]
    
    has_product_exp = False
    only_services = True if companies_worked_at else False
    
    for comp in companies_worked_at:
        if not any(service_comp in comp for service_comp in SERVICE_COMPANIES):
            has_product_exp = True  # Found at least one non-service firm
            only_services = False

    # If they spent their whole career at a service firm, apply a heavy penalty multiplier
    experience_multiplier = 0.2 if (only_services and not has_product_exp) else 1.0

    # --- 2. SEMANTIC SEARCH MATCHING ---
    # Build a context-rich string focusing on actual historical responsibilities
    history_descriptions = " ".join([job.get("description", "") for job in history if job.get("description")])
    full_text_context = f"{profile.get('headline', '')} {profile.get('summary', '')} {history_descriptions}"
    
    candidate_embedding = model.encode(full_text_context, convert_to_tensor=True)
    semantic_similarity = float(util.cos_sim(JD_EMBEDDING, candidate_embedding)[0][0])
    
    # --- 3. SKILLS IR RELEVANCE CHECK (Catching the Computer Vision trap) ---
    # Down-weight if they are pure CV/Speech with zero NLP presence
    cv_keywords = {"computer vision", "image classification", "yolo", "opencv", "robotics"}
    nlp_keywords = {"nlp", "text", "retrieval", "search", "ranking", "llm", "transformers", "embeddings"}
    
    has_cv = any(sk in skills_list for sk in cv_keywords)
    has_nlp = any(sk in skills_list for sk in nlp_keywords)
    
    if has_cv and not has_nlp:
        semantic_similarity *= 0.5  # Heavy structural penalty for wrong domain

    # --- 4. BEHAVIORAL MULTIPLIER ---
    behavior_score = 1.0
    
    # Active/Open to work gets a healthy bonus
    if signals.get("open_to_work_flag", False):
        behavior_score += 0.2
        
    # High responsiveness gets a bonus
    response_rate = signals.get("recruiter_response_rate", 0.0)
    behavior_score += (response_rate * 0.3)
    
    # Long notice period penalty (30+ days gets a slight hit, 60-90 days gets higher hit)
    notice_days = signals.get("notice_period_days", 30)
    if notice_days > 30:
        behavior_score -= 0.15

    # --- 5. COMPUTE FINAL COMPOSITE SCORE ---
    final_score = (semantic_similarity * experience_multiplier) * behavior_score
    
    return {
        "candidate_id": candidate_raw.get("candidate_id"),
        "name": profile.get("anonymized_name"),
        "final_score": round(final_score, 4),
        "semantic_similarity": round(semantic_similarity, 4),
        "only_services_flag": only_services,
        "justification": f"Semantic Match: {round(semantic_similarity*100, 1)}%. Notice Period: {notice_days} days."
    }

if __name__ == "__main__":
    # Test our scoring engine on the first candidate profile we pulled earlier
    sample_candidate = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "anonymized_name": "Ira Vora",
            "headline": "Backend Engineer | SQL, Spark, Cloud",
            "summary": "Software / data professional with 6.9 years of experience building data pipelines...",
        },
        "career_history": [
            {"company": "Mindtree", "title": "Backend Engineer", "description": "Implemented streaming data pipelines on Kafka and Spark Streaming..."},
            {"company": "Dunder Mifflin", "title": "Analytics Engineer", "description": "Built and maintained data pipelines on Apache Airflow..."}
        ],
        "skills": [{"name": "Image Classification"}, {"name": "NLP"}, {"name": "Fine-tuning LLMs"}],
        "redrob_signals": {"open_to_work_flag": True, "recruiter_response_rate": 0.34, "notice_period_days": 60}
    }
    
    result = evaluate_candidate(sample_candidate)
    print("\n--- Test Ranking Evaluation ---")
    print(json.dumps(result, indent=4))