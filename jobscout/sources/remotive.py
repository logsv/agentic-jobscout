"""Remotive.io job source."""

import logging
from datetime import datetime
from typing import List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..models import Job

logger = logging.getLogger(__name__)


class RemotiveError(Exception):
    """Remotive API error."""


def _create_session() -> requests.Session:
    """Create requests session with retry strategy."""
    session = requests.Session()
    
    # Retry strategy
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    session.headers.update({
        "User-Agent": "jobscout/1.0",
        "Accept": "application/json",
    })
    
    return session


def _parse_date(date_str: Optional[str]) -> Optional[datetime]:
    """Parse ISO date string."""
    if not date_str:
        return None
    
    try:
        # Handle various date formats
        if date_str.endswith('Z'):
            date_str = date_str[:-1] + '+00:00'
        return datetime.fromisoformat(date_str)
    except (ValueError, TypeError) as e:
        logger.warning(f"Failed to parse date '{date_str}': {e}")
        return None


def _parse_job(job_data: dict) -> Optional[Job]:
    """Parse Remotive job data to Job model."""
    try:
        # Required fields validation
        required_fields = ['id', 'title', 'company_name', 'url']
        for field in required_fields:
            if not job_data.get(field):
                logger.warning(f"Missing required field '{field}' in job data")
                return None
        
        # Extract tags from description or category
        tags = []
        if job_data.get('category'):
            tags.append(job_data['category'].lower())
        if job_data.get('job_type'):
            tags.append(job_data['job_type'].lower())
        
        # Parse location and remote status
        location = job_data.get('candidate_required_location')
        is_remote = True  # Remotive is remote-first
        candidate_region = location
        
        return Job(
            uid=Job.create_uid("remotive", str(job_data['id'])),
            source="remotive",
            platform_id=str(job_data['id']),
            title=job_data['title'],
            company=job_data['company_name'],
            location=location,
            is_remote=is_remote,
            candidate_region=candidate_region,
            url=job_data['url'],
            apply_url=job_data.get('url'),  # Same as main URL
            description=job_data.get('description'),
            tags=tags,
            posted_at=_parse_date(job_data.get('publication_date')),
        )
        
    except Exception as e:
        logger.error(f"Failed to parse Remotive job: {e}")
        return None


def fetch_jobs(
    category: Optional[str] = None,
    company_name: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 50,
    timeout: int = 30
) -> List[Job]:
    """Fetch jobs from Remotive API.
    
    Args:
        category: Job category filter
        company_name: Company name filter
        search: Search term
        limit: Maximum number of jobs
        timeout: Request timeout in seconds
        
    Returns:
        List of Job objects
        
    Raises:
        RemotiveError: On API errors
    """
    
    url = "https://remotive.io/api/remote-jobs"
    params = {}
    
    if category:
        params['category'] = category
    if company_name:
        params['company_name'] = company_name
    if search:
        params['search'] = search
    if limit:
        params['limit'] = limit
    
    session = _create_session()
    
    try:
        logger.info(f"Fetching jobs from Remotive (limit: {limit})")
        response = session.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        
        data = response.json()
        jobs_data = data.get('jobs', [])
        
        jobs = []
        for job_data in jobs_data:
            job = _parse_job(job_data)
            if job:
                jobs.append(job)
            else:
                logger.debug("Skipped malformed Remotive job")
        
        logger.info(f"Successfully fetched {len(jobs)} jobs from Remotive")
        return jobs
        
    except requests.exceptions.Timeout:
        logger.error(f"Remotive API timeout after {timeout}s")
        raise RemotiveError(f"Request timeout after {timeout}s")
    
    except requests.exceptions.HTTPError as e:
        logger.error(f"Remotive API HTTP error: {e}")
        raise RemotiveError(f"HTTP error: {e}")
    
    except requests.exceptions.RequestException as e:
        logger.error(f"Remotive API request failed: {e}")
        raise RemotiveError(f"Request failed: {e}")
    
    except (ValueError, KeyError) as e:
        logger.error(f"Remotive API response parsing failed: {e}")
        raise RemotiveError(f"Response parsing failed: {e}")
    
    finally:
        session.close()


def get_categories() -> List[str]:
    """Get available job categories."""
    return [
        "software-dev",
        "customer-service",
        "design",
        "sales",
        "marketing",
        "product",
        "data",
        "devops",
        "qa",
        "writing",
        "finance",
        "legal",
        "hr",
        "management",
    ]