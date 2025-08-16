"""Greenhouse job source."""

import logging
from datetime import datetime
from typing import List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..models import Job

logger = logging.getLogger(__name__)


class GreenhouseError(Exception):
    """Greenhouse API error."""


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


def _parse_date(date_str: Optional[str]) -> Optional[datetime]:
    """Parse ISO date string."""
    if not date_str:
        return None
    
    try:
        # Handle various date formats from Greenhouse
        if date_str.endswith('Z'):
            date_str = date_str[:-1] + '+00:00'
        return datetime.fromisoformat(date_str)
    except (ValueError, TypeError) as e:
        logger.warning(f"Failed to parse date '{date_str}': {e}")
        return None


def _extract_location_info(offices: List[dict]) -> tuple[Optional[str], bool, Optional[str]]:
    """Extract location information from Greenhouse offices data."""
    if not offices:
        return "Remote", True, None
    
    # Take first office location
    office = offices[0]
    location_name = office.get('name', 'Unknown')
    
    # Check if remote
    is_remote = 'remote' in location_name.lower()
    
    # Extract candidate region (TODO: implement based on office location structure)
    candidate_region = office.get('location', {}).get('name') if office.get('location') else None
    
    return location_name, is_remote, candidate_region


def _extract_tags(departments: List[dict]) -> List[str]:
    """Extract tags from departments data."""
    tags = []
    
    for dept in departments:
        if dept.get('name'):
            tag = dept['name'].lower().replace(' ', '-')
            tags.append(tag)
    
    return tags


def _parse_job(job_data: dict, company_name: str) -> Optional[Job]:
    """Parse Greenhouse job data to Job model."""
    try:
        # Required fields validation
        required_fields = ['id', 'title']
        for field in required_fields:
            if not job_data.get(field):
                logger.warning(f"Missing required field '{field}' in Greenhouse job")
                return None
        
        # Extract basic info
        job_id = str(job_data['id'])
        title = job_data['title']
        
        # Extract URLs
        absolute_url = job_data.get('absolute_url', '')
        if not absolute_url:
            logger.warning(f"Greenhouse job {job_id} missing absolute URL")
            return None
        
        # Extract location info
        offices = job_data.get('offices', [])
        location_name, is_remote, candidate_region = _extract_location_info(offices)
        
        # Extract tags from departments
        departments = job_data.get('departments', [])
        tags = _extract_tags(departments)
        
        # Add job type tags if available
        if job_data.get('internal_job_id'):
            tags.append('internal')
        
        return Job(
            uid=Job.create_uid("greenhouse", job_id),
            source="greenhouse",
            platform_id=job_id,
            title=title,
            company=company_name,
            location=location_name,
            is_remote=is_remote,
            candidate_region=candidate_region,
            url=absolute_url,
            apply_url=absolute_url,  # Same as main URL for Greenhouse
            description=job_data.get('content'),
            tags=tags,
            posted_at=_parse_date(job_data.get('updated_at')),
        )
        
    except Exception as e:
        logger.error(f"Failed to parse Greenhouse job: {e}")
        return None


def fetch_jobs(
    company: str,
    department_id: Optional[str] = None,
    office_id: Optional[str] = None,
    limit: int = 50,
    timeout: int = 30
) -> List[Job]:
    """Fetch jobs from Greenhouse API for a specific company.
    
    Args:
        company: Company name (required for Greenhouse API)
        department_id: Department ID filter
        office_id: Office ID filter
        limit: Maximum number of jobs
        timeout: Request timeout in seconds
        
    Returns:
        List of Job objects
        
    Raises:
        GreenhouseError: On API errors
        
    Note:
        Greenhouse requires company-specific endpoints.
        URL format: https://boards-api.greenhouse.io/v1/boards/{company}/jobs
    """
    
    if not company:
        raise GreenhouseError("Company name is required for Greenhouse API")
    
    # Build API URL
    base_url = f"https://boards-api.greenhouse.io/v1/boards/{company}/jobs"
    params = {}
    
    if department_id:
        params['department_id'] = department_id
    if office_id:
        params['office_id'] = office_id
    
    session = _create_session()
    
    try:
        logger.info(f"Fetching jobs from Greenhouse for {company} (limit: {limit})")
        response = session.get(base_url, params=params, timeout=timeout)
        response.raise_for_status()
        
        data = response.json()
        
        # Greenhouse returns {jobs: [...]} format
        jobs_data = data.get('jobs', []) if isinstance(data, dict) else []
        
        # Limit results
        jobs_data = jobs_data[:limit]
        
        jobs = []
        for job_data in jobs_data:
            job = _parse_job(job_data, company)
            if job:
                jobs.append(job)
            else:
                logger.debug("Skipped malformed Greenhouse job")
        
        logger.info(f"Successfully fetched {len(jobs)} jobs from Greenhouse ({company})")
        return jobs
        
    except requests.exceptions.Timeout:
        logger.error(f"Greenhouse API timeout after {timeout}s")
        raise GreenhouseError(f"Request timeout after {timeout}s")
    
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            logger.warning(f"Company '{company}' not found on Greenhouse")
            return []  # Return empty list instead of error
        logger.error(f"Greenhouse API HTTP error: {e}")
        raise GreenhouseError(f"HTTP error: {e}")
    
    except requests.exceptions.RequestException as e:
        logger.error(f"Greenhouse API request failed: {e}")
        raise GreenhouseError(f"Request failed: {e}")
    
    except (ValueError, KeyError) as e:
        logger.error(f"Greenhouse API response parsing failed: {e}")
        raise GreenhouseError(f"Response parsing failed: {e}")
    
    finally:
        session.close()


def fetch_departments(company: str, timeout: int = 30) -> List[dict]:
    """Fetch available departments for a company.
    
    Args:
        company: Company name
        timeout: Request timeout in seconds
        
    Returns:
        List of department objects with id and name
    """
    
    url = f"https://boards-api.greenhouse.io/v1/boards/{company}/departments"
    session = _create_session()
    
    try:
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        
        data = response.json()
        departments = data.get('departments', []) if isinstance(data, dict) else []
        
        return departments
        
    except requests.exceptions.RequestException as e:
        logger.warning(f"Failed to fetch departments for {company}: {e}")
        return []
    
    finally:
        session.close()


def fetch_offices(company: str, timeout: int = 30) -> List[dict]:
    """Fetch available offices for a company.
    
    Args:
        company: Company name
        timeout: Request timeout in seconds
        
    Returns:
        List of office objects with id and name
    """
    
    url = f"https://boards-api.greenhouse.io/v1/boards/{company}/offices"
    session = _create_session()
    
    try:
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        
        data = response.json()
        offices = data.get('offices', []) if isinstance(data, dict) else []
        
        return offices
        
    except requests.exceptions.RequestException as e:
        logger.warning(f"Failed to fetch offices for {company}: {e}")
        return []
    
    finally:
        session.close()


def fetch_jobs_multiple_companies(
    companies: List[str],
    **kwargs
) -> List[Job]:
    """Fetch jobs from multiple companies via Greenhouse API.
    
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
        except GreenhouseError as e:
            logger.warning(f"Failed to fetch jobs for {company}: {e}")
            continue
    
    logger.info(f"Fetched {len(all_jobs)} total jobs from {len(companies)} companies")
    return all_jobs


def get_common_companies() -> List[str]:
    """Get list of companies commonly using Greenhouse."""
    return [
        "airbnb", "doordash", "instacart", "lyft", "pinterest", "square",
        "tiktok", "reddit", "discord", "twitch", "roblox", "peloton",
        "stripe", "plaid", "brex", "chime", "affirm", "klarna",
        "snowflake", "databricks", "confluent", "elastic", "mongodb",
        "atlassian", "zendesk", "hubspot", "salesforce", "okta"
    ]