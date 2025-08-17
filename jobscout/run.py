"""Command-line interface for JobScout job search."""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import sqlalchemy as sa
from dotenv import load_dotenv
from tabulate import tabulate

from .db import init
from .graph import get_job_search_summary, run_job_search
from .llm_adapters import get_llm_adapter
from .models import Job
from .resume_ocr import extract_resume_text, test_ocr_dependencies
from .resume_parser import resume_to_json, skills_from_json, bullets_from_json
from .cache import load_resume_cache, save_resume_cache, is_cache_valid

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False) -> None:
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Reduce noise from external libraries
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)


def load_text_file(file_path: str) -> str:
    """Load text content from file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to read file {file_path}: {e}")
        sys.exit(1)


def load_or_parse_resume(resume_path: str, bullets_path: Optional[str] = None, force_parse: bool = False) -> tuple[str, dict, list[str], list[str]]:
    """Load and parse resume with OCR and LLM parsing.
    
    Args:
        resume_path: Path to resume file (PDF, image, or text)
        bullets_path: Optional path to separate bullets file
        force_parse: Force re-parsing even if cache exists
        
    Returns:
        Tuple of (resume_text, resume_json, resume_bullets, skills)
    """
    logger.info(f"Processing resume: {resume_path}")
    
    # Check cache first (unless force_parse is True)
    if not force_parse and is_cache_valid(resume_path):
        cache_data = load_resume_cache(resume_path)
        if cache_data:
            resume_json, cached_bullets = cache_data
            
            # Still need to extract text for backward compatibility
            try:
                resume_text = extract_resume_text(resume_path)
            except Exception as e:
                logger.warning(f"Failed to extract text from cached resume: {e}")
                resume_text = ""
            
            # Override with manual bullets if provided
            if bullets_path and os.path.exists(bullets_path):
                bullets_text = load_text_file(bullets_path)
                manual_bullets = [line.strip() for line in bullets_text.split('\n') if line.strip()]
                if manual_bullets:
                    cached_bullets = manual_bullets
                    logger.info(f"Using {len(manual_bullets)} bullets from {bullets_path}")
            
            skills = skills_from_json(resume_json)
            logger.info(f"Loaded from cache: {resume_json.get('name', 'Unknown')} - {len(skills)} skills, {len(cached_bullets)} bullets")
            
            return resume_text, resume_json, cached_bullets, skills
    
    # Cache miss or force_parse - do full processing
    logger.info("Cache miss or forced parsing - processing resume from scratch")
    
    # Extract text from resume (handles PDF, images, text files)
    try:
        resume_text = extract_resume_text(resume_path)
        logger.info(f"Extracted {len(resume_text)} characters from resume")
    except Exception as e:
        logger.error(f"Failed to extract text from resume: {e}")
        # Fallback to simple text loading for .txt files
        if resume_path.lower().endswith('.txt'):
            resume_text = load_text_file(resume_path)
        else:
            raise
    
    # Parse resume to structured JSON using LLM
    try:
        resume_json = resume_to_json(resume_text)
        logger.info(f"Parsed resume for: {resume_json.get('name', 'Unknown')}")
    except Exception as e:
        logger.warning(f"Failed to parse resume with LLM: {e}")
        # Create minimal JSON structure
        resume_json = {
            "name": "Unknown",
            "skills": {"primary": [], "secondary": [], "tools": []},
            "experience": [],
            "achievements": []
        }
    
    # Extract skills and bullets from parsed JSON
    skills = skills_from_json(resume_json)
    resume_bullets = bullets_from_json(resume_json)
    
    # Override bullets if separate file provided
    if bullets_path and os.path.exists(bullets_path):
        bullets_text = load_text_file(bullets_path)
        manual_bullets = [line.strip() for line in bullets_text.split('\n') if line.strip()]
        if manual_bullets:
            resume_bullets = manual_bullets
            logger.info(f"Using {len(manual_bullets)} bullets from {bullets_path}")
    
    # Save to cache for future use
    try:
        save_resume_cache(resume_path, resume_json, resume_bullets)
    except Exception as e:
        logger.warning(f"Failed to save resume cache: {e}")
    
    logger.info(f"Extracted {len(skills)} skills and {len(resume_bullets)} bullet points")
    
    return resume_text, resume_json, resume_bullets, skills


def parse_csv_list(csv_string: Optional[str]) -> List[str]:
    """Parse comma-separated string into list."""
    if not csv_string:
        return []
    return [item.strip() for item in csv_string.split(',') if item.strip()]


def create_database_engine() -> sa.Engine:
    """Create database engine from environment or default."""
    db_url = os.getenv('DATABASE_URL', 'sqlite:///jobscout.db')
    
    try:
        engine = sa.create_engine(db_url)
        init(engine)
        logger.info(f"Connected to database: {db_url}")
        return engine
    except Exception as e:
        logger.error(f"Failed to connect to database: {e}")
        sys.exit(1)


def format_job_table(jobs: List[Job], top_n: int = 20) -> str:
    """Format jobs as a table for display."""
    if not jobs:
        return "No jobs found."
    
    # Limit to top N jobs
    display_jobs = jobs[:top_n]
    
    # Prepare table data
    headers = ['#', 'Score', 'Company', 'Title', 'Location', 'Source', 'Apply URL']
    rows = []
    
    for i, job in enumerate(display_jobs, 1):
        score = f"{job.score:.3f}" if job.score is not None else "N/A"
        location = job.location or "Not specified"
        apply_url = job.apply_url or job.url
        
        # Truncate long fields for display
        title = job.title[:50] + "..." if len(job.title) > 50 else job.title
        company = job.company[:20] + "..." if len(job.company) > 20 else job.company
        source = job.source.title()
        
        # Truncate URL for display
        display_url = apply_url[:60] + "..." if len(apply_url) > 60 else apply_url
        
        rows.append([i, score, company, title, location, source, display_url])
    
    return tabulate(rows, headers=headers, tablefmt='grid', stralign='left')


def print_job_details(jobs: List[Job], detailed: bool = False) -> None:
    """Print detailed job information."""
    if not jobs:
        print("No jobs found.")
        return
    
    print(f"\n📊 Found {len(jobs)} jobs")
    print("=" * 80)
    
    for i, job in enumerate(jobs[:20], 1):  # Top 20 only
        score_str = f"{job.score:.3f}" if job.score is not None else "N/A"
        fit_label = job.fit_label.title() if job.fit_label else "Unknown"
        
        print(f"\n{i}. {job.title} at {job.company}")
        print(f"   Score: {score_str} ({fit_label}) | Source: {job.source.title()}")
        print(f"   Location: {job.location or 'Not specified'}")
        
        if detailed and job.description:
            # Show first 200 chars of description
            desc = job.description[:200] + "..." if len(job.description) > 200 else job.description
            print(f"   Description: {desc}")
        
        if job.tags:
            print(f"   Tags: {', '.join(job.tags[:5])}")
        
        print(f"   Apply: {job.apply_url or job.url}")
    
    if len(jobs) > 20:
        print(f"\n... and {len(jobs) - 20} more jobs")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='JobScout - AI-powered job search and application tracker',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic search
  python -m jobscout.run --query "python django" --skills "Python,Django,PostgreSQL"
  
  # Full search with resume
  python -m jobscout.run \\
    --query "senior python developer" \\
    --skills "Python,Django,FastAPI,AWS" \\
    --lever-companies "techcorp,webcorp" \\
    --greenhouse-boards "datacorp,aicompany" \\
    --resume-path resume.txt \\
    --bullets-path achievements.txt \\
    --top-n 30
  
  # Search with cover letter generation
  python -m jobscout.run --query "machine learning" --generate-letters
        """
    )
    
    # Search parameters
    parser.add_argument(
        '--query', '-q',
        type=str,
        help='Search query/keywords (e.g., "python django remote")'
    )
    
    parser.add_argument(
        '--skills',
        type=str,
        help='Comma-separated list of skills (e.g., "Python,Django,AWS")'
    )
    
    parser.add_argument(
        '--lever-companies',
        type=str,
        help='Comma-separated list of Lever company names'
    )
    
    parser.add_argument(
        '--greenhouse-boards',
        type=str,
        help='Comma-separated list of Greenhouse company names'
    )
    
    parser.add_argument(
        '--ashby-boards',
        type=str,
        help='Comma-separated list of Ashby organization IDs'
    )
    
    # Resume and achievements
    parser.add_argument(
        '--resume-path',
        type=str,
        help='Path to resume file (PDF, image, or text)'
    )
    
    parser.add_argument(
        '--force-parse',
        action='store_true',
        help='Force re-parsing of resume even if cache exists'
    )
    
    parser.add_argument(
        '--bullets-path',
        type=str,
        help='Path to file with resume bullet points/achievements'
    )
    
    # Output options
    parser.add_argument(
        '--top-n',
        type=int,
        default=20,
        help='Number of top jobs to display (default: 20)'
    )
    
    parser.add_argument(
        '--format',
        choices=['table', 'detailed', 'summary'],
        default='table',
        help='Output format (default: table)'
    )
    
    # Processing options
    parser.add_argument(
        '--max-jobs',
        type=int,
        default=100,
        help='Maximum jobs to process (default: 100)'
    )
    
    parser.add_argument(
        '--shortlist-size',
        type=int,
        default=20,
        help='Number of jobs for cover letter generation (default: 20)'
    )
    
    parser.add_argument(
        '--generate-letters',
        action='store_true',
        help='Generate cover letters for top jobs'
    )
    
    # Configuration
    parser.add_argument(
        '--env-file',
        type=str,
        default='.env',
        help='Path to .env file (default: .env)'
    )
    
    parser.add_argument(
        '--db-url',
        type=str,
        help='Database URL (overrides DATABASE_URL env var)'
    )
    
    # Logging
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress most output except results'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    if not args.quiet:
        setup_logging(args.verbose)
    
    # Load environment
    if os.path.exists(args.env_file):
        load_dotenv(args.env_file)
        logger.info(f"Loaded environment from {args.env_file}")
    
    # Override database URL if provided
    if args.db_url:
        os.environ['DATABASE_URL'] = args.db_url
    
    try:
        # Create database engine
        engine = create_database_engine()
        
        # Parse input parameters
        skills = parse_csv_list(args.skills)
        lever_companies = parse_csv_list(args.lever_companies)
        greenhouse_boards = parse_csv_list(args.greenhouse_boards)
        ashby_boards = parse_csv_list(args.ashby_boards)
        
        # Load and parse resume if provided
        resume_text = None
        resume_json = {}
        resume_bullets = []
        parsed_skills = []
        
        if args.resume_path:
            if not os.path.exists(args.resume_path):
                logger.error(f"Resume file not found: {args.resume_path}")
                sys.exit(1)
            
            try:
                resume_text, resume_json, resume_bullets, parsed_skills = load_or_parse_resume(
                    args.resume_path, args.bullets_path, args.force_parse
                )
                logger.info(f"Successfully processed resume for {resume_json.get('name', 'Unknown')}")
            except Exception as e:
                logger.error(f"Failed to process resume: {e}")
                # Fallback to simple text loading
                resume_text = load_text_file(args.resume_path)
                logger.info(f"Loaded resume as plain text from {args.resume_path}")
                
                # Load bullets file if provided
                if args.bullets_path and os.path.exists(args.bullets_path):
                    bullets_text = load_text_file(args.bullets_path)
                    resume_bullets = [line.strip() for line in bullets_text.split('\n') if line.strip()]
                    logger.info(f"Loaded {len(resume_bullets)} bullet points from {args.bullets_path}")
        
        # Merge manually specified skills with parsed skills
        if parsed_skills:
            combined_skills = list(skills)  # Start with manually specified skills
            for skill in parsed_skills:
                if skill not in combined_skills:
                    combined_skills.append(skill)
            skills = combined_skills
            logger.info(f"Combined skills: {len(skills)} total ({len(parsed_skills)} from resume)")
        
        # Get LLM adapter if generating cover letters
        llm = None
        if args.generate_letters:
            try:
                llm = get_llm_adapter()
                logger.info(f"Using LLM adapter: {llm.__class__.__name__}")
            except Exception as e:
                logger.warning(f"Failed to get LLM adapter: {e}")
                logger.warning("Cover letters will use fallback templates")
        
        # Print search configuration
        if not args.quiet:
            print("🔍 JobScout Search Configuration")
            print("=" * 50)
            print(f"Query: {args.query or 'None'}")
            print(f"Skills: {', '.join(skills) if skills else 'None'}")
            print(f"Lever companies: {', '.join(lever_companies) if lever_companies else 'None'}")
            print(f"Greenhouse boards: {', '.join(greenhouse_boards) if greenhouse_boards else 'None'}")
            print(f"Ashby boards: {', '.join(ashby_boards) if ashby_boards else 'None'}")
            print(f"Resume provided: {'Yes' if resume_text else 'No'}")
            print(f"Bullets provided: {len(resume_bullets)} items")
            print(f"Generate cover letters: {'Yes' if args.generate_letters else 'No'}")
            print(f"Max jobs: {args.max_jobs}")
            print(f"Shortlist size: {args.shortlist_size}")
            print()
        
        # Run job search
        if not args.quiet:
            print("🚀 Starting job search...")
        
        result = run_job_search(
            query=args.query,
            lever_companies=lever_companies,
            greenhouse_boards=greenhouse_boards,
            ashby_boards=ashby_boards,
            skills=skills,
            resume_bullets=resume_bullets,
            resume_text=resume_text,
            engine=engine,
            llm=llm,
            max_jobs=args.max_jobs,
            shortlist_size=args.shortlist_size if args.generate_letters else 0
        )
        
        # Extract results
        shortlist = result.get('shortlist', [])
        cover_letters = result.get('cover_letters', {})
        stats = result.get('stats', {})
        
        # Display results based on format
        if args.format == 'summary':
            summary = get_job_search_summary(result)
            print(summary)
        
        elif args.format == 'detailed':
            print_job_details(shortlist, detailed=True)
            
            # Show cover letter info if generated
            if cover_letters:
                print(f"\n📝 Generated {len(cover_letters)} cover letters")
                for job_uid, letter in cover_letters.items():
                    job = next((j for j in shortlist if j.uid == job_uid), None)
                    if job:
                        print(f"   ✅ {job.company} - {job.title} ({len(letter)} chars)")
        
        elif args.format == 'table':
            if shortlist:
                print("\n📋 Top Jobs Found")
                print("=" * 120)
                table = format_job_table(shortlist, args.top_n)
                print(table)
                
                # Show statistics
                print(f"\n📊 Search Statistics")
                print(f"   Total jobs collected: {stats.get('raw_jobs', 0)}")
                print(f"   After filtering: {stats.get('filtered_jobs', 0)}")
                print(f"   Top jobs: {stats.get('top_jobs', 0)}")
                print(f"   Shortlist: {stats.get('shortlist_size', 0)}")
                if cover_letters:
                    print(f"   Cover letters: {stats.get('cover_letters_generated', 0)}")
            else:
                print("No jobs found matching your criteria.")
        
        # Save shortlist to file if requested
        if shortlist and not args.quiet:
            output_file = f"jobscout_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write("JobScout Search Results\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(f"Search Query: {args.query}\n")
                    f.write(f"Skills: {', '.join(skills)}\n")
                    f.write(f"Total Results: {len(shortlist)}\n\n")
                    
                    for i, job in enumerate(shortlist, 1):
                        f.write(f"{i}. {job.title} at {job.company}\n")
                        f.write(f"   Score: {job.score:.3f} | Source: {job.source}\n")
                        f.write(f"   Location: {job.location}\n")
                        f.write(f"   Apply: {job.apply_url or job.url}\n")
                        if job.description:
                            f.write(f"   Description: {job.description[:200]}...\n")
                        f.write("\n")
                        
                        # Add cover letter if available
                        if job.uid in cover_letters:
                            f.write("   Cover Letter:\n")
                            f.write("   " + "-" * 50 + "\n")
                            letter_lines = cover_letters[job.uid].split('\n')
                            for line in letter_lines:
                                f.write(f"   {line}\n")
                            f.write("   " + "-" * 50 + "\n\n")
                
                print(f"\n💾 Results saved to: {output_file}")
            except Exception as e:
                logger.warning(f"Failed to save results to file: {e}")
        
    except KeyboardInterrupt:
        print("\n⚠️  Search interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Job search failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()