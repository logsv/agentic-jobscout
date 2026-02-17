"""Job search workflow using LangGraph StateGraph."""

import logging
from typing import Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph
from sqlalchemy.engine import Engine

from .db import already_applied, init, upsert_job
from .filters import india_remote_ok
from .integrations.notion_sync import push_to_notion
from .letters import generate_cover_letter
from .llm_adapters import LLMAdapter, get_llm_adapter
from .models import Job
from .scoring import fit_score, job_uid
from .sources import ashby, greenhouse, lever, remoteok, remotive

logger = logging.getLogger(__name__)


class JobSearchState(TypedDict, total=False):
    """State for job search workflow."""
    
    # Input parameters
    query: Optional[str]
    lever_companies: Optional[List[str]]
    greenhouse_boards: Optional[List[str]]
    ashby_boards: Optional[List[str]]
    skills: Optional[List[str]]
    resume_bullets: Optional[List[str]]
    resume_text: Optional[str]
    
    # Intermediate state
    raw_jobs: List[Job]
    filtered_jobs: List[Job]
    scored_jobs: List[Job]
    top_jobs: List[Job]
    shortlist: List[Job]
    
    # Generated outputs
    cover_letters: Dict[str, str]
    
    # Configuration
    engine: Optional[Engine]
    llm: Optional[LLMAdapter]
    max_jobs: int
    shortlist_size: int


class JobSearchError(Exception):
    """Job search workflow error."""


def collect_sources(state: JobSearchState) -> JobSearchState:
    """Collect jobs from all configured sources.
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with raw_jobs populated
    """
    
    logger.info("Starting job collection from all sources")
    all_jobs = []
    
    query = state.get("query", "")
    lever_companies = state.get("lever_companies", [])
    greenhouse_boards = state.get("greenhouse_boards", [])
    ashby_boards = state.get("ashby_boards", [])
    
    # Collect from Remotive
    try:
        logger.info("Fetching jobs from Remotive")
        remotive_jobs = remotive.fetch_jobs(
            search=query,
            category="software-dev",
            limit=50
        )
        all_jobs.extend(remotive_jobs)
        logger.info(f"Collected {len(remotive_jobs)} jobs from Remotive")
    except Exception as e:
        logger.error(f"Failed to fetch from Remotive: {e}")
    
    # Collect from RemoteOK
    try:
        logger.info("Fetching jobs from RemoteOK")
        # Extract tags from query for RemoteOK
        tags = []
        if query:
            # Simple keyword extraction for tags
            common_tags = ["python", "javascript", "react", "nodejs", "golang", "rust"]
            tags = [tag for tag in common_tags if tag in query.lower()]
        
        remoteok_jobs = remoteok.fetch_jobs(
            tags=tags if tags else None,
            limit=50
        )
        all_jobs.extend(remoteok_jobs)
        logger.info(f"Collected {len(remoteok_jobs)} jobs from RemoteOK")
    except Exception as e:
        logger.error(f"Failed to fetch from RemoteOK: {e}")
    
    # Collect from Lever companies
    if lever_companies:
        try:
            logger.info(f"Fetching jobs from {len(lever_companies)} Lever companies")
            lever_jobs = lever.fetch_jobs_multiple_companies(
                companies=lever_companies,
                limit=20  # Per company
            )
            all_jobs.extend(lever_jobs)
            logger.info(f"Collected {len(lever_jobs)} jobs from Lever")
        except Exception as e:
            logger.error(f"Failed to fetch from Lever: {e}")
    
    # Collect from Greenhouse boards
    if greenhouse_boards:
        try:
            logger.info(f"Fetching jobs from {len(greenhouse_boards)} Greenhouse boards")
            greenhouse_jobs = greenhouse.fetch_jobs_multiple_companies(
                companies=greenhouse_boards,
                limit=20  # Per company
            )
            all_jobs.extend(greenhouse_jobs)
            logger.info(f"Collected {len(greenhouse_jobs)} jobs from Greenhouse")
        except Exception as e:
            logger.error(f"Failed to fetch from Greenhouse: {e}")
    
    # Collect from Ashby boards
    if ashby_boards:
        try:
            logger.info(f"Fetching jobs from {len(ashby_boards)} Ashby boards")
            ashby_jobs = ashby.fetch_jobs_multiple_organizations(
                organization_ids=ashby_boards,
                limit=20  # Per organization
            )
            all_jobs.extend(ashby_jobs)
            logger.info(f"Collected {len(ashby_jobs)} jobs from Ashby")
        except Exception as e:
            logger.error(f"Failed to fetch from Ashby: {e}")
    
    logger.info(f"Total jobs collected: {len(all_jobs)}")
    
    return {
        **state,
        "raw_jobs": all_jobs
    }


def filter_and_score(state: JobSearchState) -> JobSearchState:
    """Filter jobs and compute scores.
    
    Args:
        state: Current workflow state with raw_jobs
        
    Returns:
        Updated state with filtered, scored, and top jobs
    """
    
    logger.info("Starting job filtering and scoring")
    
    raw_jobs = state.get("raw_jobs", [])
    engine = state.get("engine")
    skills = state.get("skills", [])
    resume_text = state.get("resume_text", "")
    max_jobs = state.get("max_jobs", 100)
    
    if not raw_jobs:
        logger.warning("No raw jobs to process")
        return {
            **state,
            "filtered_jobs": [],
            "scored_jobs": [],
            "top_jobs": []
        }
    
    # Apply India remote filter
    logger.info("Applying India remote filter")
    india_friendly_jobs = []
    for job in raw_jobs:
        if india_remote_ok(job):
            india_friendly_jobs.append(job)
    
    logger.info(f"India-friendly jobs: {len(india_friendly_jobs)}/{len(raw_jobs)}")
    
    # Deduplicate by job UID
    logger.info("Deduplicating jobs by UID")
    seen_uids = set()
    deduplicated_jobs = []
    
    for job in india_friendly_jobs:
        uid = job_uid(job)
        if uid not in seen_uids:
            seen_uids.add(uid)
            deduplicated_jobs.append(job)
    
    logger.info(f"After deduplication: {len(deduplicated_jobs)} jobs")
    
    # Filter out already applied jobs
    if engine:
        logger.info("Filtering out already applied jobs")
        not_applied_jobs = []
        
        for job in deduplicated_jobs:
            try:
                uid = job_uid(job)
                if not already_applied(engine, uid):
                    not_applied_jobs.append(job)
            except Exception as e:
                logger.warning(f"Error checking application status for {job.uid}: {e}")
                # Include job if we can't check (conservative approach)
                not_applied_jobs.append(job)
        
        logger.info(f"After filtering applied jobs: {len(not_applied_jobs)} jobs")
        filtered_jobs = not_applied_jobs
    else:
        logger.warning("No database engine provided, skipping applied jobs filter")
        filtered_jobs = deduplicated_jobs
    
    # Compute scores
    logger.info("Computing job fit scores")
    scored_jobs = []
    
    for job in filtered_jobs:
        try:
            score, label = fit_score(job, resume_text, skills)
            
            # Update job with score
            job.score = score
            job.fit_label = label.lower()
            
            scored_jobs.append(job)
            
        except Exception as e:
            logger.warning(f"Failed to score job {job.uid}: {e}")
            # Include job with default score
            job.score = 0.0
            job.fit_label = "no"
            scored_jobs.append(job)
    
    # Sort by score and keep top jobs
    scored_jobs.sort(key=lambda j: j.score or 0.0, reverse=True)
    top_jobs = scored_jobs[:max_jobs]
    
    logger.info(f"Top {len(top_jobs)} jobs selected")
    if top_jobs:
        logger.info(f"Score range: {top_jobs[0].score:.3f} - {top_jobs[-1].score:.3f}")
    
    # Save jobs to database
    if engine:
        logger.info("Saving jobs to database")
        saved_count = 0
        for job in top_jobs:
            try:
                upsert_job(engine, job)
                saved_count += 1
            except Exception as e:
                logger.error(f"Failed to save job {job.uid}: {e}")
        
        logger.info(f"Saved {saved_count}/{len(top_jobs)} jobs to database")
    
    return {
        **state,
        "filtered_jobs": filtered_jobs,
        "scored_jobs": scored_jobs,
        "top_jobs": top_jobs
    }


def generate_letters_and_push(state: JobSearchState) -> JobSearchState:
    """Generate cover letters for shortlist and push to Notion.
    
    Args:
        state: Current workflow state with top_jobs
        
    Returns:
        Updated state with shortlist and cover_letters
    """
    
    logger.info("Starting cover letter generation")
    
    top_jobs = state.get("top_jobs", [])
    shortlist_size = state.get("shortlist_size", 20)
    skills = state.get("skills", [])
    resume_bullets = state.get("resume_bullets", [])
    llm = state.get("llm")
    
    if not top_jobs:
        logger.warning("No top jobs for cover letter generation")
        return {
            **state,
            "shortlist": [],
            "cover_letters": {}
        }
    
    # Select shortlist
    shortlist = top_jobs[:shortlist_size]
    logger.info(f"Generating cover letters for shortlist of {len(shortlist)} jobs")
    
    # Get LLM adapter if not provided
    if llm is None:
        try:
            llm = get_llm_adapter()
        except Exception as e:
            logger.error(f"Failed to get LLM adapter: {e}")
            # Continue without cover letter generation
            return {
                **state,
                "shortlist": shortlist,
                "cover_letters": {}
            }
    
    # Generate cover letters
    cover_letters = {}
    
    for i, job in enumerate(shortlist, 1):
        try:
            logger.info(f"Generating cover letter {i}/{len(shortlist)}: {job.company} - {job.title}")
            
            cover_letter = generate_cover_letter(
                llm=llm,
                job=job,
                skills=skills,
                resume_bullets=resume_bullets,
                fallback_on_error=True
            )
            
            cover_letters[job.uid] = cover_letter
            
            # Push to Notion if configured
            try:
                push_success = push_to_notion(job, cover_letter)
                if push_success:
                    logger.info(f"Pushed job {job.uid} to Notion successfully")
                else:
                    logger.warning(f"Failed to push job {job.uid} to Notion")
            except Exception as e:
                logger.error(f"Error pushing job {job.uid} to Notion: {e}")
                # Continue processing other jobs even if Notion push fails
            
        except Exception as e:
            logger.error(f"Failed to generate cover letter for {job.uid}: {e}")
            continue
    
    logger.info(f"Generated {len(cover_letters)} cover letters")
    
    return {
        **state,
        "shortlist": shortlist,
        "cover_letters": cover_letters
    }


def create_job_search_graph() -> StateGraph:
    """Create the job search workflow graph.
    
    Returns:
        Configured StateGraph for job search
    """
    
    # Create the graph
    graph = StateGraph(JobSearchState)
    
    # Add nodes
    graph.add_node("collect_sources", collect_sources)
    graph.add_node("filter_and_score", filter_and_score)
    graph.add_node("generate_letters_and_push", generate_letters_and_push)
    
    # Add edges
    graph.add_edge("collect_sources", "filter_and_score")
    graph.add_edge("filter_and_score", "generate_letters_and_push")
    
    # Set entry point
    graph.set_entry_point("collect_sources")
    graph.set_finish_point("generate_letters_and_push")
    
    return graph


def run_job_search(
    query: Optional[str] = None,
    lever_companies: Optional[List[str]] = None,
    greenhouse_boards: Optional[List[str]] = None,
    ashby_boards: Optional[List[str]] = None,
    skills: Optional[List[str]] = None,
    resume_bullets: Optional[List[str]] = None,
    resume_text: Optional[str] = None,
    engine: Optional[Engine] = None,
    llm: Optional[LLMAdapter] = None,
    max_jobs: int = 100,
    shortlist_size: int = 20
) -> Dict:
    """Run the complete job search workflow.
    
    Args:
        query: Search query/keywords
        lever_companies: List of Lever company names
        greenhouse_boards: List of Greenhouse company names
        ashby_boards: List of Ashby organization IDs
        skills: Candidate's skills
        resume_bullets: Resume achievements
        resume_text: Full resume text for scoring
        engine: Database engine
        llm: LLM adapter for cover letters
        max_jobs: Maximum jobs to keep after scoring
        shortlist_size: Number of top jobs for cover letters
        
    Returns:
        Final workflow state with shortlist and cover letters
        
    Raises:
        JobSearchError: On workflow failures
    """
    
    try:
        # Initialize database if engine provided
        if engine:
            init(engine)
        
        # Create initial state
        initial_state: JobSearchState = {
            "query": query,
            "lever_companies": lever_companies or [],
            "greenhouse_boards": greenhouse_boards or [],
            "ashby_boards": ashby_boards or [],
            "skills": skills or [],
            "resume_bullets": resume_bullets or [],
            "resume_text": resume_text or "",
            "engine": engine,
            "llm": llm,
            "max_jobs": max_jobs,
            "shortlist_size": shortlist_size,
            "raw_jobs": [],
            "filtered_jobs": [],
            "scored_jobs": [],
            "top_jobs": [],
            "shortlist": [],
            "cover_letters": {}
        }
        
        # Create and compile graph
        graph = create_job_search_graph()
        compiled_graph = graph.compile()
        
        # Run the workflow
        logger.info("Starting job search workflow")
        final_state = compiled_graph.invoke(initial_state)
        
        # Extract results
        shortlist = final_state.get("shortlist", [])
        cover_letters = final_state.get("cover_letters", {})
        
        logger.info(f"Job search completed: {len(shortlist)} jobs in shortlist")
        
        return {
            "shortlist": shortlist,
            "cover_letters": cover_letters,
            "stats": {
                "raw_jobs": len(final_state.get("raw_jobs", [])),
                "filtered_jobs": len(final_state.get("filtered_jobs", [])),
                "scored_jobs": len(final_state.get("scored_jobs", [])),
                "top_jobs": len(final_state.get("top_jobs", [])),
                "shortlist_size": len(shortlist),
                "cover_letters_generated": len(cover_letters)
            }
        }
        
    except Exception as e:
        logger.error(f"Job search workflow failed: {e}")
        raise JobSearchError(f"Workflow failed: {e}") from e


def build_graph():
    """Build and return a compiled LangGraph for job search workflow.
    
    This function creates a graph that accepts state dict with:
    - query, skills, resume_text, resume_bullets
    - lever_companies, greenhouse_boards, ashby_boards
    - jobs, shortlist (usually empty initially)
    
    Returns:
        Compiled LangGraph that can be invoked with state dict
    """
    graph = create_job_search_graph()
    return graph.compile()


def get_job_search_summary(result: Dict) -> str:
    """Get a human-readable summary of job search results.
    
    Args:
        result: Result from run_job_search()
        
    Returns:
        Formatted summary string
    """
    
    stats = result.get("stats", {})
    shortlist = result.get("shortlist", [])
    
    summary = f"""
Job Search Summary:
==================
• Total jobs collected: {stats.get('raw_jobs', 0)}
• After filtering: {stats.get('filtered_jobs', 0)}
• After scoring: {stats.get('scored_jobs', 0)}
• Top jobs saved: {stats.get('top_jobs', 0)}
• Shortlist size: {stats.get('shortlist_size', 0)}
• Cover letters generated: {stats.get('cover_letters_generated', 0)}

Top Jobs:
"""
    
    for i, job in enumerate(shortlist[:5], 1):
        summary += f"{i}. {job.title} at {job.company} (Score: {job.score:.3f})\n"
    
    if len(shortlist) > 5:
        summary += f"... and {len(shortlist) - 5} more jobs\n"
    
    return summary.strip()


