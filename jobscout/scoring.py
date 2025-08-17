"""Job scoring and ranking using ML models."""

import hashlib
import logging
import os
from typing import List, Tuple, Union

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .models import Job

logger = logging.getLogger(__name__)


class OllamaEmbeddingAdapter:
    """Adapter for using Ollama for embeddings."""
    
    def __init__(self, base_url: str = None, model: str = "all-minilm"):
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = model or os.getenv("OLLAMA_EMBEDDING_MODEL", "all-minilm")
    
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generate embeddings using Ollama."""
        try:
            import requests
            
            # Convert single string to list
            if isinstance(texts, str):
                texts = [texts]
                single_text = True
            else:
                single_text = False
            
            embeddings = []
            for text in texts:
                response = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={
                        "model": self.model,
                        "prompt": text
                    },
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()
                embeddings.append(data["embedding"])
            
            result = np.array(embeddings)
            
            # Return single embedding if input was single string
            if single_text:
                return result[0]
            
            return result
            
        except Exception as e:
            logger.error(f"Ollama embedding failed: {e}")
            raise
    
    def is_available(self) -> bool:
        """Check if Ollama is available."""
        try:
            import requests
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False


class _SentenceTransformerSingleton:
    """Singleton for SentenceTransformer model with Ollama support."""
    
    _instance = None
    _model = None
    _use_ollama = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_model(self) -> Union[SentenceTransformer, OllamaEmbeddingAdapter]:
        """Get or create embedding model."""
        if self._model is None:
            self._use_ollama = os.getenv("USE_OLLAMA_EMBEDDINGS", "false").lower() == "true"
            
            if self._use_ollama:
                try:
                    logger.info("Initializing Ollama embedding adapter with all-MiniLM-L6-v2")
                    ollama_adapter = OllamaEmbeddingAdapter()
                    if ollama_adapter.is_available():
                        self._model = ollama_adapter
                        logger.info("Ollama embedding adapter initialized successfully")
                    else:
                        logger.warning("Ollama not available, falling back to SentenceTransformer")
                        self._use_ollama = False
                except Exception as e:
                    logger.error(f"Failed to initialize Ollama adapter: {e}")
                    logger.info("Falling back to SentenceTransformer")
                    self._use_ollama = False
            
            if not self._use_ollama:
                try:
                    logger.info("Loading SentenceTransformer model: all-MiniLM-L6-v2")
                    self._model = SentenceTransformer('all-MiniLM-L6-v2')
                    logger.info("SentenceTransformer model loaded successfully")
                except Exception as e:
                    logger.error(f"Failed to load SentenceTransformer model: {e}")
                    raise
        
        return self._model


def get_sentence_transformer() -> Union[SentenceTransformer, OllamaEmbeddingAdapter]:
    """Get singleton embedding model instance."""
    return _SentenceTransformerSingleton().get_model()


def job_uid(job: Job) -> str:
    """Generate SHA256 hash for job uniqueness.
    
    Args:
        job: Job object
        
    Returns:
        SHA256 hash of source|platform_id|url
    """
    
    # Create unique string from job identifiers
    unique_string = f"{job.source}|{job.platform_id}|{job.url}"
    
    # Generate SHA256 hash
    hash_object = hashlib.sha256(unique_string.encode('utf-8'))
    return hash_object.hexdigest()


def skills_coverage(required_terms: List[str], text: str) -> float:
    """Calculate skill coverage using semantic similarity.
    
    Args:
        required_terms: List of required skills/terms
        text: Job description or resume text
        
    Returns:
        Coverage score between 0.0 and 1.0
    """
    
    if not required_terms or not text:
        return 0.0
    
    try:
        model = get_sentence_transformer()
        
        # Clean and prepare text
        text_clean = text.lower().strip()
        if not text_clean:
            return 0.0
        
        # Encode required terms and text
        term_embeddings = model.encode(required_terms)
        text_embedding = model.encode([text_clean])
        
        # Calculate similarities between each term and the text
        similarities = cosine_similarity(term_embeddings, text_embedding).flatten()
        
        # Use a threshold for "skill present"
        threshold = 0.3  # Adjust based on needs
        coverage_scores = [max(0.0, (sim - threshold) / (1.0 - threshold)) for sim in similarities]
        
        # Return average coverage
        return float(np.mean(coverage_scores))
        
    except Exception as e:
        logger.error(f"Error calculating skills coverage: {e}")
        return 0.0


def _extract_job_text(job: Job) -> str:
    """Extract searchable text from job."""
    parts = [
        job.title,
        job.company,
        job.description or "",
        " ".join(job.tags),
        job.location or ""
    ]
    return " ".join(parts).strip()


def _calculate_semantic_similarity(text1: str, text2: str) -> float:
    """Calculate semantic similarity between two texts."""
    if not text1 or not text2:
        return 0.0
    
    try:
        model = get_sentence_transformer()
        
        # Encode both texts
        embeddings = model.encode([text1, text2])
        
        # Calculate cosine similarity
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return float(max(0.0, similarity))
        
    except Exception as e:
        logger.error(f"Error calculating semantic similarity: {e}")
        return 0.0


def _calculate_keyword_matches(job_text: str, resume_text: str, skills: List[str]) -> float:
    """Calculate keyword-based matching score."""
    if not job_text or not resume_text:
        return 0.0
    
    job_lower = job_text.lower()
    resume_lower = resume_text.lower()
    
    # Count skill overlaps
    skill_matches = 0
    for skill in skills:
        skill_lower = skill.lower()
        if skill_lower in job_lower and skill_lower in resume_lower:
            skill_matches += 1
    
    # Normalize by number of skills
    skill_score = skill_matches / len(skills) if skills else 0.0
    
    # Simple keyword overlap
    job_words = set(job_lower.split())
    resume_words = set(resume_lower.split())
    
    # Filter out common words
    common_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'a', 'an'}
    job_words = job_words - common_words
    resume_words = resume_words - common_words
    
    if not job_words:
        keyword_score = 0.0
    else:
        overlap = len(job_words.intersection(resume_words))
        keyword_score = overlap / len(job_words)
    
    # Combine skill and keyword scores
    return (skill_score * 0.7) + (keyword_score * 0.3)


def fit_score(job: Job, resume_text: str, skills: List[str]) -> Tuple[float, str]:
    """Calculate job fit score using multiple factors.
    
    Args:
        job: Job object to score
        resume_text: Candidate's resume text
        skills: List of candidate's skills
        
    Returns:
        Tuple of (score, label) where:
        - score: Float between 0.0 and 1.0
        - label: 'Good' (≥0.72), 'Maybe' (≥0.55), or 'No' (<0.55)
    """
    
    if not resume_text or not resume_text.strip():
        return 0.0, "No"
    
    try:
        # Extract job text
        job_text = _extract_job_text(job)
        
        if not job_text:
            return 0.0, "No"
        
        # Calculate semantic similarity between job and resume
        semantic_score = _calculate_semantic_similarity(job_text, resume_text)
        
        # Calculate keyword-based matches
        keyword_score = _calculate_keyword_matches(job_text, resume_text, skills)
        
        # Calculate skills coverage in job description
        skills_score = skills_coverage(skills, job_text) if skills else 0.0
        
        # Weight the different components
        weights = {
            'semantic': 0.4,
            'keyword': 0.35,
            'skills': 0.25
        }
        
        final_score = (
            semantic_score * weights['semantic'] +
            keyword_score * weights['keyword'] +
            skills_score * weights['skills']
        )
        
        # Clamp score to [0, 1]
        final_score = max(0.0, min(1.0, final_score))
        
        # Determine label based on thresholds
        if final_score >= 0.72:
            label = "Good"
        elif final_score >= 0.55:
            label = "Maybe"
        else:
            label = "No"
        
        logger.debug(
            f"Job {job.uid} scored {final_score:.3f} ({label}) - "
            f"semantic: {semantic_score:.3f}, keyword: {keyword_score:.3f}, skills: {skills_score:.3f}"
        )
        
        return final_score, label
        
    except Exception as e:
        logger.error(f"Error calculating fit score for job {job.uid}: {e}")
        return 0.0, "No"


def score_jobs_batch(jobs: List[Job], resume_text: str, skills: List[str]) -> List[Tuple[Job, float, str]]:
    """Score multiple jobs efficiently.
    
    Args:
        jobs: List of jobs to score
        resume_text: Candidate's resume text
        skills: List of candidate's skills
        
    Returns:
        List of tuples (job, score, label) sorted by score descending
    """
    
    if not jobs:
        return []
    
    logger.info(f"Scoring {len(jobs)} jobs for candidate")
    
    scored_jobs = []
    
    for job in jobs:
        try:
            score, label = fit_score(job, resume_text, skills)
            scored_jobs.append((job, score, label))
        except Exception as e:
            logger.warning(f"Failed to score job {job.uid}: {e}")
            scored_jobs.append((job, 0.0, "No"))
    
    # Sort by score descending
    scored_jobs.sort(key=lambda x: x[1], reverse=True)
    
    # Log scoring summary
    good_count = sum(1 for _, _, label in scored_jobs if label == "Good")
    maybe_count = sum(1 for _, _, label in scored_jobs if label == "Maybe")
    no_count = sum(1 for _, _, label in scored_jobs if label == "No")
    
    logger.info(f"Scoring complete: {good_count} Good, {maybe_count} Maybe, {no_count} No")
    
    return scored_jobs


def get_top_matches(jobs: List[Job], resume_text: str, skills: List[str], limit: int = 10) -> List[Job]:
    """Get top job matches for a candidate.
    
    Args:
        jobs: List of jobs to score
        resume_text: Candidate's resume text  
        skills: List of candidate's skills
        limit: Maximum number of jobs to return
        
    Returns:
        List of top-scoring jobs
    """
    
    scored_jobs = score_jobs_batch(jobs, resume_text, skills)
    
    # Return only jobs with scores
    top_jobs = [job for job, score, label in scored_jobs[:limit]]
    
    return top_jobs


def update_job_scores(jobs: List[Job], resume_text: str, skills: List[str]) -> None:
    """Update job objects with calculated scores in-place.
    
    Args:
        jobs: List of jobs to update
        resume_text: Candidate's resume text
        skills: List of candidate's skills
    """
    
    scored_results = score_jobs_batch(jobs, resume_text, skills)
    
    # Create lookup for scores
    score_lookup = {job_uid(job): (score, label) for job, score, label in scored_results}
    
    # Update job objects
    for job in jobs:
        uid = job_uid(job)
        if uid in score_lookup:
            score, label = score_lookup[uid]
            job.score = score
            job.fit_label = label.lower()  # Store as lowercase to match model expectations
    
    logger.info(f"Updated scores for {len(jobs)} jobs")


def calculate_resume_job_similarity(resume_text: str, job: Job) -> dict:
    """Calculate detailed similarity metrics between resume and job.
    
    Args:
        resume_text: Candidate's resume text
        job: Job object
        
    Returns:
        Dictionary with detailed similarity metrics
    """
    
    job_text = _extract_job_text(job)
    
    metrics = {
        'semantic_similarity': _calculate_semantic_similarity(resume_text, job_text),
        'keyword_overlap': _calculate_keyword_matches(job_text, resume_text, []),
        'job_uid': job_uid(job),
        'job_title': job.title,
        'company': job.company,
    }
    
    return metrics