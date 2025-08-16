"""Lever job source."""

import logging
from datetime import datetime
from typing import List, Optional
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..models import Job

logger = logging.getLogger(__name__)


class LeverError(Exception):
    """Lever API error."""


def _create_session() -> requests.Session:
    """Create requests session with retry strategy."""
    session = requests.Session()
    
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


def _parse_date(date_ms: Optional[int]) -> Optional[datetime]:
    """Parse millisecond timestamp to datetime."""
    if not date_ms:
        return None
    
    try:
        return datetime.fromtimestamp(int(date_ms) / 1000)
    except (ValueError, TypeError, OSError) as e:
        logger.warning(f"Failed to parse timestamp '{date_ms}': {e}")
        return None


def _extract_location_info(categories: dict, location: dict) -> tuple[Optional[str], bool, Optional[str]]:
    """Extract location information from Lever job data."""
    # Get location name
    location_name = location.get('name') if location else None
    
    # Check if remote
    is_remote = False
    if categories and isinstance(categories, dict):
        commitment = categories.get('commitment', '').lower()
        location_type = categories.get('location', '').lower()
        is_remote = 'remote' in commitment or 'remote' in location_type
    
    # Default to remote if no location specified
    if not location_name:
        location_name = "Remote"
        is_remote = True
    
    # Extract candidate region (TODO: implement based on Lever's location structure)
    candidate_region = None
    
    return location_name, is_remote, candidate_region


def _parse_job(job_data: dict, company_name: str) -> Optional[Job]:
    """Parse Lever job data to Job model."""
    try:
        # Required fields validation
        required_fields = ['id', 'text']
        for field in required_fields:
            if not job_data.get(field):
                logger.warning(f"Missing required field '{field}' in Lever job")
                return None
        
        # Extract basic info
        job_id = job_data['id']
        title = job_data['text']
        
        # Extract URLs
        hosted_url = job_data.get('hostedUrl', '')
        apply_url = job_data.get('applyUrl', hosted_url)
        
        if not hosted_url:
            logger.warning(f"Lever job {job_id} missing hosted URL")
            return None
        
        # Extract location info
        location_data = job_data.get('categories', {})
        workplace_type = job_data.get('workplaceType', 'unspecified')
        location_name, is_remote, candidate_region = _extract_location_info(
            location_data, job_data.get('location', {})
        )
        
        # Handle workplace type
        if workplace_type.lower() in ['remote', 'hybrid']:
            is_remote = True
            if not location_name or location_name == "Remote":
                location_name = workplace_type.title()
        
        # Extract tags from categories
        tags = []
        if location_data:
            if location_data.get('team'):
                tags.append(location_data['team'].lower())
            if location_data.get('department'):
                tags.append(location_data['department'].lower())
            if location_data.get('level'):
                tags.append(location_data['level'].lower())
        
        return Job(
            uid=Job.create_uid("lever", job_id),
            source="lever",
            platform_id=job_id,
            title=title,
            company=company_name,
            location=location_name,
            is_remote=is_remote,
            candidate_region=candidate_region,
            url=hosted_url,
            apply_url=apply_url,
            description=job_data.get('description'),
            tags=tags,
            posted_at=_parse_date(job_data.get('createdAt')),
        )
        
    except Exception as e:
        logger.error(f"Failed to parse Lever job: {e}")
        return None


def fetch_jobs(
    company: str,
    team: Optional[str] = None,
    level: Optional[str] = None,
    commitment: Optional[str] = None,
    location: Optional[str] = None,
    limit: int = 50,
    timeout: int = 30
) -> List[Job]:
    """Fetch jobs from Lever API for a specific company.
    
    Args:
        company: Company name (required for Lever API)
        team: Team/department filter
        level: Seniority level filter
        commitment: Employment type filter
        location: Location filter
        limit: Maximum number of jobs
        timeout: Request timeout in seconds
        
    Returns:
        List of Job objects
        
    Raises:
        LeverError: On API errors
        
    Note:
        Lever requires company-specific endpoints. 
        URL format: https://api.lever.co/v0/postings/{company}
    """
    
    if not company:
        raise LeverError("Company name is required for Lever API")
    
    # Build API URL
    base_url = f"https://api.lever.co/v0/postings/{company}"
    params = {}
    
    if team:
        params['team'] = team
    if level:
        params['level'] = level
    if commitment:
        params['commitment'] = commitment
    if location:
        params['location'] = location
    if limit:
        params['limit'] = limit
    
    session = _create_session()
    
    try:
        logger.info(f"Fetching jobs from Lever for {company} (limit: {limit})")
        response = session.get(base_url, params=params, timeout=timeout)
        response.raise_for_status()
        
        data = response.json()
        jobs_data = data if isinstance(data, list) else []
        
        jobs = []
        for job_data in jobs_data:
            job = _parse_job(job_data, company)
            if job:
                jobs.append(job)
            else:
                logger.debug("Skipped malformed Lever job")
        
        logger.info(f"Successfully fetched {len(jobs)} jobs from Lever ({company})")
        return jobs
        
    except requests.exceptions.Timeout:
        logger.error(f"Lever API timeout after {timeout}s")
        raise LeverError(f"Request timeout after {timeout}s")
    
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            logger.warning(f"Company '{company}' not found on Lever")
            return []  # Return empty list instead of error for missing companies
        logger.error(f"Lever API HTTP error: {e}")
        raise LeverError(f"HTTP error: {e}")
    
    except requests.exceptions.RequestException as e:
        logger.error(f"Lever API request failed: {e}")
        raise LeverError(f"Request failed: {e}")
    
    except (ValueError, KeyError) as e:
        logger.error(f"Lever API response parsing failed: {e}")
        raise LeverError(f"Response parsing failed: {e}")
    
    finally:
        session.close()


def fetch_jobs_multiple_companies(
    companies: List[str],
    **kwargs
) -> List[Job]:
    """Fetch jobs from multiple companies via Lever API.
    
    Args:
        companies: List of company names
        **kwargs: Additional arguments passed to fetch_jobs
        
    Returns:
        List of Job objects from all companies
    """
    all_jobs = []
    
    for company in companies:
        try:
            jobs = fetch_jobs(company, **kwargs)
            all_jobs.extend(jobs)
        except LeverError as e:
            logger.warning(f"Failed to fetch jobs for {company}: {e}")
            continue
    
    logger.info(f"Fetched {len(all_jobs)} total jobs from {len(companies)} companies")
    return all_jobs


def get_common_companies() -> List[str]:
    """Get list of companies commonly using Lever."""
    return [
        "netflix", "shopify", "canva", "figma", "notion", "linear",
        "vercel", "stripe", "coinbase", "robinhood", "mercury",
        "retool", "segment", "mixpanel", "amplitude", "datadog",
        "mongodb", "elastic", "hashicorp", "docker", "gitlab",
        "github", "slack", "zoom", "dropbox", "box", "palantir"
    ]