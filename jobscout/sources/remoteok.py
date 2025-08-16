"""RemoteOK job source."""

import logging
import time
from datetime import datetime
from typing import List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..models import Job

logger = logging.getLogger(__name__)


class RemoteOKError(Exception):
    """RemoteOK API error."""


def _create_session() -> requests.Session:
    """Create requests session with retry strategy."""
    session = requests.Session()
    
    retry_strategy = Retry(
        total=3,
        backoff_factor=2,  # Longer backoff for RemoteOK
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


def _parse_date(timestamp: Optional[int]) -> Optional[datetime]:
    """Parse Unix timestamp to datetime."""
    if not timestamp:
        return None
    
    try:
        return datetime.fromtimestamp(int(timestamp))
    except (ValueError, TypeError, OSError) as e:
        logger.warning(f"Failed to parse timestamp '{timestamp}': {e}")
        return None


def _parse_tags(job_data: dict) -> List[str]:
    """Extract tags from job data."""
    tags = []
    
    # RemoteOK uses individual boolean fields for tags
    tag_fields = [
        'javascript', 'python', 'react', 'nodejs', 'aws', 'docker',
        'kubernetes', 'postgresql', 'mongodb', 'typescript', 'vue',
        'angular', 'golang', 'rust', 'devops', 'frontend', 'backend',
        'fullstack', 'mobile', 'ios', 'android', 'flutter', 'reactnative'
    ]
    
    for field in tag_fields:
        if job_data.get(field):
            tags.append(field)
    
    # Add any other tags from tags field
    if isinstance(job_data.get('tags'), list):
        tags.extend(job_data['tags'])
    
    return list(set(tags))  # Remove duplicates


def _normalize_location(location: Optional[str]) -> tuple[Optional[str], bool, Optional[str]]:
    """Normalize location data."""
    if not location:
        return "Remote", True, None
    
    location = location.strip()
    
    # Common remote indicators
    remote_indicators = ["🌎", "🌍", "🌏", "worldwide", "remote", "anywhere"]
    if any(indicator in location.lower() for indicator in remote_indicators):
        return "Remote", True, None
    
    # Extract region/country if available
    candidate_region = None
    if "/" in location:
        parts = location.split("/")
        candidate_region = parts[-1].strip()
    
    return location, False, candidate_region


def _parse_job(job_data: dict) -> Optional[Job]:
    """Parse RemoteOK job data to Job model."""
    try:
        # Skip metadata entries
        if not isinstance(job_data, dict) or 'id' not in job_data:
            return None
        
        # Required fields validation
        required_fields = ['id', 'position', 'company']
        for field in required_fields:
            if not job_data.get(field):
                logger.warning(f"Missing required field '{field}' in RemoteOK job")
                return None
        
        # Parse location and remote status
        raw_location = job_data.get('location', '')
        location, is_remote, candidate_region = _normalize_location(raw_location)
        
        # Build job URL
        job_id = job_data['id']
        job_url = f"https://remoteok.io/remote-jobs/{job_id}"
        if job_data.get('url'):
            job_url = job_data['url']
        
        # Parse apply URL
        apply_url = job_data.get('apply_url') or job_url
        
        return Job(
            uid=Job.create_uid("remoteok", str(job_id)),
            source="remoteok",
            platform_id=str(job_id),
            title=job_data['position'],
            company=job_data['company'],
            location=location,
            is_remote=is_remote,
            candidate_region=candidate_region,
            url=job_url,
            apply_url=apply_url,
            description=job_data.get('description'),
            tags=_parse_tags(job_data),
            posted_at=_parse_date(job_data.get('date')),
        )
        
    except Exception as e:
        logger.error(f"Failed to parse RemoteOK job: {e}")
        return None


def fetch_jobs(
    tags: Optional[List[str]] = None,
    search: Optional[str] = None,
    limit: int = 50,
    timeout: int = 30
) -> List[Job]:
    """Fetch jobs from RemoteOK API.
    
    Args:
        tags: Technology tags to filter by
        search: Search term (TODO: implement when API supports it)
        limit: Maximum number of jobs
        timeout: Request timeout in seconds
        
    Returns:
        List of Job objects
        
    Raises:
        RemoteOKError: On API errors
    """
    
    # Build URL with tags filter
    base_url = "https://remoteok.io/api"
    if tags:
        # RemoteOK supports tag filtering in URL path
        tag_path = "+".join(tags)
        url = f"{base_url}/{tag_path}"
    else:
        url = base_url
    
    session = _create_session()
    
    try:
        logger.info(f"Fetching jobs from RemoteOK (limit: {limit})")
        
        # Rate limiting - RemoteOK is strict about this
        time.sleep(1)
        
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        
        # RemoteOK returns array where first element is metadata
        data = response.json()
        if not isinstance(data, list) or len(data) < 1:
            logger.warning("RemoteOK returned unexpected response format")
            return []
        
        # Skip first element (metadata) and limit results
        jobs_data = data[1:limit+1] if len(data) > 1 else []
        
        jobs = []
        for job_data in jobs_data:
            job = _parse_job(job_data)
            if job:
                jobs.append(job)
            else:
                logger.debug("Skipped malformed RemoteOK job")
        
        logger.info(f"Successfully fetched {len(jobs)} jobs from RemoteOK")
        return jobs
        
    except requests.exceptions.Timeout:
        logger.error(f"RemoteOK API timeout after {timeout}s")
        raise RemoteOKError(f"Request timeout after {timeout}s")
    
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 429:
            logger.error("RemoteOK rate limit exceeded")
            raise RemoteOKError("Rate limit exceeded - reduce request frequency")
        logger.error(f"RemoteOK API HTTP error: {e}")
        raise RemoteOKError(f"HTTP error: {e}")
    
    except requests.exceptions.RequestException as e:
        logger.error(f"RemoteOK API request failed: {e}")
        raise RemoteOKError(f"Request failed: {e}")
    
    except (ValueError, TypeError) as e:
        logger.error(f"RemoteOK API response parsing failed: {e}")
        raise RemoteOKError(f"Response parsing failed: {e}")
    
    finally:
        session.close()


def get_popular_tags() -> List[str]:
    """Get popular technology tags."""
    return [
        "javascript", "python", "react", "nodejs", "aws", "docker",
        "kubernetes", "postgresql", "mongodb", "typescript", "vue",
        "angular", "golang", "rust", "devops", "frontend", "backend",
        "fullstack", "mobile", "ios", "android", "flutter", "reactnative",
        "machine-learning", "data-science", "blockchain", "crypto",
        "fintech", "saas", "startup", "enterprise"
    ]