"""Cover letter generation using LLM."""

import logging
import os
from typing import List, Optional, Dict, Any

from .llm_adapters import LLMAdapter, LLMError, get_llm_adapter
from .llm.ollama_adapter import ollama_chat, check_ollama_health, OllamaError
from .models import Job
from .config import get_config

logger = logging.getLogger(__name__)


class CoverLetterError(Exception):
    """Cover letter generation error."""


# System prompt for Ollama chat-based cover letter generation
LETTER_SYSTEM = (
    "You are a precise, concise job application writer. Limit to 150 words. "
    "Structure: short intro; 2–3 bullets with quantified impact; brief close. "
    "Mirror JD terminology and technologies. Avoid clichés."
)


def cover_letter_messages(job: Job, skills: List[str], resume_bullets: List[str]) -> List[Dict[str, str]]:
    """Compose messages for Ollama chat-based cover letter generation.
    
    Args:
        job: Job object with details
        skills: List of candidate's key skills
        resume_bullets: List of resume bullet points/achievements
        
    Returns:
        List of message dictionaries for chat API
    """
    # Format skills and highlights
    skills_text = ", ".join(skills[:8]) if skills else "various technical skills"
    highlights_text = "\n".join(f"- {b}" for b in resume_bullets[:4]) if resume_bullets else "- Strong technical background"
    
    # Extract key requirements from job tags and description
    job_requirements = ", ".join((job.tags or [])[:10]) if job.tags else "technical skills"
    
    user_content = f"""Job:
- Title: {job.title}
- Company: {job.company}
- Remote/Location: {job.location or "Not specified"}
- Key requirements (from JD): {job_requirements}

Candidate:
- Skills: {skills_text}
- Highlights:
{highlights_text}

Constraints:
- Mention India/IST overlap if relevant.
- 2–3 bullets; quantify impact; avoid fluff; <=150 words."""
    
    return [
        {"role": "system", "content": LETTER_SYSTEM},
        {"role": "user", "content": user_content.strip()}
    ]


def compose_prompt(job: Job, skills: List[str], resume_bullets: List[str]) -> str:
    """Compose LLM prompt for cover letter generation.
    
    Args:
        job: Job object with details
        skills: List of candidate's key skills
        resume_bullets: List of resume bullet points/achievements
        
    Returns:
        Formatted prompt string for LLM
    """
    
    # Format skills list
    skills_text = ", ".join(skills) if skills else "various technical skills"
    
    # Format resume bullets
    if resume_bullets:
        bullets_text = "\n".join(f"• {bullet}" for bullet in resume_bullets[:5])  # Limit to top 5
    else:
        bullets_text = "• Strong technical background and problem-solving abilities"
    
    # Extract job requirements from description
    job_description = job.description or "No detailed description provided."
    
    # Build the prompt
    prompt = f"""Write a professional cover letter for the following job application:

**Job Details:**
- Position: {job.title}
- Company: {job.company}
- Location: {job.location or 'Not specified'}

**Job Description:**
{job_description[:1000]}{'...' if len(job_description) > 1000 else ''}

**Candidate Skills:**
{skills_text}

**Key Achievements (use relevant ones):**
{bullets_text}

**Instructions:**
1. Write a compelling cover letter that highlights relevant experience
2. Match the candidate's skills to the job requirements
3. Use specific achievements from the resume bullets where applicable
4. Keep it professional but engaging
5. Length: 3-4 paragraphs
6. Don't include placeholder text like [Your Name] - leave signature area blank
7. Focus on value proposition and cultural fit
8. Avoid overly generic statements

**Format:**
Start with "Dear Hiring Manager," and structure as:
- Opening paragraph: Interest in role and brief value proposition
- Middle paragraph(s): Relevant experience and achievements  
- Closing paragraph: Call to action and enthusiasm

Cover Letter:"""

    return prompt


def generate_cover_letter(
    llm: Optional[LLMAdapter],
    job: Job,
    skills: List[str],
    resume_bullets: List[str],
    fallback_on_error: bool = True
) -> str:
    """Generate a cover letter for a job application.
    
    Args:
        llm: LLM adapter instance (if None, will auto-detect)
        job: Job to apply for
        skills: Candidate's key skills
        resume_bullets: Resume achievements/bullet points
        fallback_on_error: Whether to return template on LLM errors
        
    Returns:
        Generated cover letter text
        
    Raises:
        CoverLetterError: If generation fails and fallback disabled
    """
    
    # Get configuration
    config = get_config()
    
    # Check if cover letter generation is disabled
    if config.llm.disable_cover_letters:
        logger.info("Cover letter generation disabled by configuration")
        return _get_fallback_letter(job, skills)
    
    # Try Ollama chat API first if configured
    if config.llm.provider == "ollama" and config.ollama.letter_model:
        if not check_ollama_health():
            logger.warning("Ollama not available, skipping direct Ollama call")
        else:
            try:
                logger.info(f"Generating cover letter with Ollama: {config.ollama.letter_model}")
                messages = cover_letter_messages(job, skills, resume_bullets)
                
                cover_letter = ollama_chat(
                    messages=messages,
                    model=config.ollama.letter_model,
                    temperature=0.3  # Low temperature for consistent, professional output
                )
                
                # Basic validation
                if cover_letter and len(cover_letter.strip()) >= 50:
                    logger.info("Cover letter generated successfully with Ollama")
                    return cover_letter.strip()
                else:
                    logger.warning("Ollama generated insufficient content, falling back")
                    
            except OllamaError as e:
                logger.warning(f"Ollama generation failed: {e}, falling back to LLM adapter")
    
    # Fallback to traditional LLM adapter
    if llm is None:
        try:
            llm = get_llm_adapter()
        except LLMError as e:
            logger.error(f"Failed to get LLM adapter: {e}")
            if fallback_on_error:
                return _get_fallback_letter(job, skills)
            raise CoverLetterError(f"LLM adapter unavailable: {e}")
    
    try:
        # Compose the prompt
        prompt = compose_prompt(job, skills, resume_bullets)
        
        # Generate cover letter
        logger.info(f"Generating cover letter for {job.company} - {job.title}")
        cover_letter = llm.generate(prompt)
        
        # Basic validation
        if not cover_letter or len(cover_letter.strip()) < 100:
            raise CoverLetterError("Generated cover letter too short or empty")
        
        logger.info("Cover letter generated successfully")
        return cover_letter.strip()
        
    except LLMError as e:
        logger.error(f"LLM generation failed: {e}")
        if fallback_on_error:
            logger.info("Using fallback template")
            return _get_fallback_letter(job, skills)
        raise CoverLetterError(f"Cover letter generation failed: {e}")
    
    except Exception as e:
        logger.error(f"Unexpected error generating cover letter: {e}")
        if fallback_on_error:
            return _get_fallback_letter(job, skills)
        raise CoverLetterError(f"Cover letter generation failed: {e}")


def _get_fallback_letter(job: Job, skills: List[str]) -> str:
    """Generate a fallback cover letter template.
    
    Args:
        job: Job details
        skills: Candidate skills
        
    Returns:
        Template cover letter with job-specific details
    """
    
    skills_text = ", ".join(skills[:5]) if skills else "relevant technical skills"
    
    return f"""Dear Hiring Manager,

I am writing to express my strong interest in the {job.title} position at {job.company}. With my background in {skills_text}, I am excited about the opportunity to contribute to your team and help drive your company's continued success.

In my previous roles, I have developed expertise in the key technologies and methodologies that align with your requirements. My experience includes building scalable applications, collaborating effectively with cross-functional teams, and delivering high-quality solutions that meet business objectives. I am particularly drawn to {job.company}'s mission and would welcome the opportunity to apply my technical skills in this environment.

I am confident that my passion for technology, combined with my proven track record of success, makes me a strong candidate for this role. I would appreciate the opportunity to discuss how my experience and enthusiasm can benefit your organization.

Thank you for considering my application. I look forward to hearing from you.

Best regards,

---
Note: This is a template cover letter. Please customize with specific details about your experience and achievements before sending."""


def generate_batch_cover_letters(
    jobs: List[Job],
    skills: List[str],
    resume_bullets: List[str],
    llm: Optional[LLMAdapter] = None,
    max_concurrent: int = 3
) -> dict[str, str]:
    """Generate cover letters for multiple jobs.
    
    Args:
        jobs: List of jobs to generate letters for
        skills: Candidate's skills
        resume_bullets: Resume achievements
        llm: LLM adapter (if None, will auto-detect)
        max_concurrent: Maximum concurrent generations (for rate limiting)
        
    Returns:
        Dictionary mapping job UID to cover letter text
    """
    
    if not jobs:
        return {}
    
    # Get LLM adapter
    if llm is None:
        try:
            llm = get_llm_adapter()
        except LLMError as e:
            logger.error(f"Failed to get LLM adapter for batch generation: {e}")
            # Return fallback letters for all jobs
            return {
                job.uid: _get_fallback_letter(job, skills) 
                for job in jobs
            }
    
    results = {}
    
    logger.info(f"Generating cover letters for {len(jobs)} jobs")
    
    # Process jobs sequentially to avoid rate limits
    for i, job in enumerate(jobs, 1):
        try:
            logger.info(f"Generating letter {i}/{len(jobs)}: {job.company}")
            
            cover_letter = generate_cover_letter(
                llm=llm,
                job=job,
                skills=skills,
                resume_bullets=resume_bullets,
                fallback_on_error=True
            )
            
            results[job.uid] = cover_letter
            
            # Simple rate limiting - pause between requests
            if i < len(jobs) and hasattr(llm, '__class__') and 'Stub' not in llm.__class__.__name__:
                import time
                time.sleep(1)  # 1 second delay between API calls
                
        except Exception as e:
            logger.error(f"Failed to generate letter for {job.company}: {e}")
            results[job.uid] = _get_fallback_letter(job, skills)
    
    logger.info(f"Batch generation complete: {len(results)}/{len(jobs)} letters generated")
    return results


def validate_cover_letter(cover_letter: str, job: Job) -> tuple[bool, List[str]]:
    """Validate generated cover letter quality.
    
    Args:
        cover_letter: Generated cover letter text
        job: Job details for validation
        
    Returns:
        Tuple of (is_valid, list_of_issues)
    """
    
    issues = []
    
    # Basic length check
    if len(cover_letter.strip()) < 200:
        issues.append("Cover letter too short (< 200 characters)")
    
    if len(cover_letter.strip()) > 3000:
        issues.append("Cover letter too long (> 3000 characters)")
    
    # Check for required elements
    lower_text = cover_letter.lower()
    
    if "dear" not in lower_text and "hello" not in lower_text:
        issues.append("Missing greeting")
    
    if job.company.lower() not in lower_text:
        issues.append(f"Company name '{job.company}' not mentioned")
    
    if job.title.lower() not in lower_text:
        issues.append(f"Job title '{job.title}' not mentioned")
    
    # Check for placeholder text
    placeholders = ["[your name]", "[company]", "[position]", "xxx", "lorem ipsum"]
    for placeholder in placeholders:
        if placeholder in lower_text:
            issues.append(f"Contains placeholder text: {placeholder}")
    
    # Check for generic phrases (warning signs)
    generic_phrases = [
        "i am writing to apply",
        "please find my resume attached",
        "i look forward to hearing from you"
    ]
    
    generic_count = sum(1 for phrase in generic_phrases if phrase in lower_text)
    if generic_count >= 2:
        issues.append("Contains too many generic phrases")
    
    is_valid = len(issues) == 0
    return is_valid, issues


def get_cover_letter_stats(cover_letter: str) -> dict:
    """Get statistics about a cover letter.
    
    Args:
        cover_letter: Cover letter text
        
    Returns:
        Dictionary with statistics
    """
    
    text = cover_letter.strip()
    
    return {
        "character_count": len(text),
        "word_count": len(text.split()),
        "paragraph_count": len([p for p in text.split('\n\n') if p.strip()]),
        "sentence_count": len([s for s in text.split('.') if s.strip()]),
        "avg_sentence_length": len(text.split()) / max(1, len([s for s in text.split('.') if s.strip()])),
    }