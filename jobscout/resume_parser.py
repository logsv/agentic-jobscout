"""Resume parsing using local LLM for structured data extraction."""

import json
import os
import re
import logging
from typing import Dict, List, Optional, Any
from .llm.ollama_adapter import ollama_generate, OllamaError
from .config import get_config

logger = logging.getLogger(__name__)

# Standard resume JSON schema
RESUME_JSON_SCHEMA = {
    "name": "",
    "email": "",
    "phone": "",
    "location": "",
    "links": [{"type": "LinkedIn|GitHub|Portfolio|Other", "url": ""}],
    "skills": {
        "primary": [],
        "secondary": [],
        "tools": []
    },
    "experience": [
        {
            "company": "",
            "role": "",
            "start": "",
            "end": "",
            "location": "",
            "summary": "",
            "bullets": []
        }
    ],
    "education": [
        {
            "school": "",
            "degree": "",
            "year": ""
        }
    ],
    "certifications": [],
    "achievements": []
}


def resume_to_json(resume_text: str, model: Optional[str] = None) -> Dict[str, Any]:
    """Parse resume text into structured JSON using local LLM.
    
    Args:
        resume_text: Raw resume text
        model: Ollama model to use (defaults to config.ollama.parser_model)
        
    Returns:
        Structured resume data as dictionary
        
    Raises:
        ValueError: If LLM fails to return valid JSON
        Exception: If LLM request fails
    """
    config = get_config()
    
    if not model:
        model = config.ollama.parser_model
    
    logger.info(f"Parsing resume with model: {model}")
    
    # Prepare the schema as a JSON string
    schema_str = json.dumps(RESUME_JSON_SCHEMA, ensure_ascii=False, indent=2)
    
    # Truncate text for smaller models (keep within context window)
    truncated_text = resume_text[:18000]
    if len(resume_text) > 18000:
        logger.warning(f"Resume text truncated from {len(resume_text)} to 18000 characters")
    
    # Construct the parsing prompt
    prompt = f"""Extract the following RESUME into strict JSON that matches this schema exactly.
Return ONLY JSON, no prose or explanations.

SCHEMA:
{schema_str}

RESUME:
\"\"\"{truncated_text}\"\"\"

JSON OUTPUT:"""
    
    try:
        # Generate response with JSON mode
        raw_response = ollama_generate(
            prompt=prompt,
            model=model,
            temperature=0.1,  # Low temperature for consistent output
            json_mode=True
        )
        
        logger.debug(f"Raw LLM response: {raw_response[:500]}...")
        
        # Try to parse the JSON response
        try:
            parsed_json = json.loads(raw_response)
            logger.info("Successfully parsed resume to JSON")
            return _validate_and_clean_json(parsed_json)
            
        except json.JSONDecodeError:
            # Try to extract JSON from response if model added extra text
            logger.warning("Direct JSON parsing failed, attempting to extract JSON")
            extracted_json = _extract_json_from_text(raw_response)
            if extracted_json:
                return _validate_and_clean_json(extracted_json)
            else:
                raise ValueError("LLM did not return valid JSON")
                
    except OllamaError as e:
        logger.error(f"Ollama resume parsing failed: {e}")
        raise Exception(f"Failed to parse resume with Ollama: {e}")
    except Exception as e:
        logger.error(f"Resume parsing failed: {e}")
        raise Exception(f"Failed to parse resume with LLM: {e}")


def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON from text that may contain additional content.
    
    Args:
        text: Text that may contain JSON
        
    Returns:
        Parsed JSON dict or None if not found
    """
    # Try to find JSON between braces
    patterns = [
        r'\{.*\}',  # Match from first { to last }
        r'```json\s*(\{.*?\})\s*```',  # JSON in code blocks
        r'```\s*(\{.*?\})\s*```',  # JSON in generic code blocks
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.DOTALL)
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue
    
    return None


def _validate_and_clean_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and clean parsed JSON data.
    
    Args:
        data: Raw parsed JSON data
        
    Returns:
        Cleaned and validated JSON data
    """
    # Ensure required top-level keys exist
    cleaned = {
        "name": str(data.get("name", "")).strip(),
        "email": str(data.get("email", "")).strip(),
        "phone": str(data.get("phone", "")).strip(),
        "location": str(data.get("location", "")).strip(),
        "links": [],
        "skills": {
            "primary": [],
            "secondary": [],
            "tools": []
        },
        "experience": [],
        "education": [],
        "certifications": [],
        "achievements": []
    }
    
    # Clean links
    if isinstance(data.get("links"), list):
        for link in data["links"]:
            if isinstance(link, dict) and link.get("url"):
                cleaned["links"].append({
                    "type": str(link.get("type", "Other")).strip(),
                    "url": str(link["url"]).strip()
                })
    
    # Clean skills
    skills = data.get("skills", {})
    if isinstance(skills, dict):
        for skill_type in ["primary", "secondary", "tools"]:
            skill_list = skills.get(skill_type, [])
            if isinstance(skill_list, list):
                cleaned["skills"][skill_type] = [str(s).strip() for s in skill_list if s]
    
    # Clean experience
    if isinstance(data.get("experience"), list):
        for exp in data["experience"]:
            if isinstance(exp, dict):
                clean_exp = {
                    "company": str(exp.get("company", "")).strip(),
                    "role": str(exp.get("role", "")).strip(),
                    "start": str(exp.get("start", "")).strip(),
                    "end": str(exp.get("end", "")).strip(),
                    "location": str(exp.get("location", "")).strip(),
                    "summary": str(exp.get("summary", "")).strip(),
                    "bullets": []
                }
                
                # Clean bullets
                bullets = exp.get("bullets", [])
                if isinstance(bullets, list):
                    clean_exp["bullets"] = [str(b).strip() for b in bullets if b]
                
                cleaned["experience"].append(clean_exp)
    
    # Clean education
    if isinstance(data.get("education"), list):
        for edu in data["education"]:
            if isinstance(edu, dict):
                cleaned["education"].append({
                    "school": str(edu.get("school", "")).strip(),
                    "degree": str(edu.get("degree", "")).strip(),
                    "year": str(edu.get("year", "")).strip()
                })
    
    # Clean certifications and achievements
    for field in ["certifications", "achievements"]:
        if isinstance(data.get(field), list):
            cleaned[field] = [str(item).strip() for item in data[field] if item]
    
    return cleaned


def bullets_from_json(resume_json: Dict[str, Any]) -> List[str]:
    """Extract bullet points from parsed resume JSON.
    
    Args:
        resume_json: Parsed resume dictionary
        
    Returns:
        List of resume bullet points for cover letter generation
    """
    bullets = []
    
    # Extract bullets from experience
    for exp in resume_json.get("experience", []):
        exp_bullets = exp.get("bullets", [])
        # Take up to 3 bullets per job
        bullets.extend(exp_bullets[:3])
    
    # If no bullets found, synthesize from summaries
    if not bullets:
        logger.info("No bullet points found, synthesizing from experience summaries")
        for exp in resume_json.get("experience", []):
            summary = exp.get("summary", "").strip()
            if summary:
                bullets.append(summary)
    
    # Add achievements if we still need more content
    if len(bullets) < 3:
        achievements = resume_json.get("achievements", [])
        bullets.extend(achievements[:3])
    
    # Limit to top 6 bullets for cover letter generation
    return bullets[:6]


def skills_from_json(resume_json: Dict[str, Any]) -> List[str]:
    """Extract skills list from parsed resume JSON.
    
    Args:
        resume_json: Parsed resume dictionary
        
    Returns:
        Combined list of skills for job matching
    """
    skills = []
    skills_data = resume_json.get("skills", {})
    
    if isinstance(skills_data, dict):
        # Combine all skill categories
        for category in ["primary", "secondary", "tools"]:
            skill_list = skills_data.get(category, [])
            if isinstance(skill_list, list):
                skills.extend(skill_list)
    
    # Remove duplicates and empty strings
    unique_skills = []
    for skill in skills:
        skill = str(skill).strip()
        if skill and skill not in unique_skills:
            unique_skills.append(skill)
    
    return unique_skills


def cache_resume_data(file_path: str, resume_json: Dict[str, Any]) -> str:
    """Cache parsed resume data to disk for reuse.
    
    Args:
        file_path: Original resume file path
        resume_json: Parsed resume data
        
    Returns:
        Path to cached JSON file
    """
    cache_path = file_path + ".parsed.json"
    
    try:
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(resume_json, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Cached resume data to: {cache_path}")
        return cache_path
        
    except Exception as e:
        logger.warning(f"Failed to cache resume data: {e}")
        return ""


def load_cached_resume_data(file_path: str) -> Optional[Dict[str, Any]]:
    """Load cached resume data if available and fresh.
    
    Args:
        file_path: Original resume file path
        
    Returns:
        Cached resume data or None if not available/stale
    """
    cache_path = file_path + ".parsed.json"
    
    try:
        if not os.path.exists(cache_path):
            return None
        
        # Check if cache is newer than original file
        cache_mtime = os.path.getmtime(cache_path)
        file_mtime = os.path.getmtime(file_path)
        
        if cache_mtime < file_mtime:
            logger.info("Cache is stale, will re-parse resume")
            return None
        
        with open(cache_path, 'r', encoding='utf-8') as f:
            resume_json = json.load(f)
        
        logger.info(f"Loaded cached resume data from: {cache_path}")
        return resume_json
        
    except Exception as e:
        logger.warning(f"Failed to load cached resume data: {e}")
        return None


def parse_resume_with_cache(file_path: str, resume_text: str, model: Optional[str] = None) -> Dict[str, Any]:
    """Parse resume with caching for better performance.
    
    Args:
        file_path: Path to original resume file
        resume_text: Extracted resume text
        model: Ollama model to use
        
    Returns:
        Parsed resume data
    """
    # Try to load from cache first
    cached_data = load_cached_resume_data(file_path)
    if cached_data:
        return cached_data
    
    # Parse with LLM
    resume_json = resume_to_json(resume_text, model)
    
    # Cache the result
    cache_resume_data(file_path, resume_json)
    
    return resume_json