"""Ashby job source."""

import logging
from datetime import datetime
from typing import List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..models import Job

logger = logging.getLogger(__name__)


class AshbyError(Exception):
    """Ashby API error."""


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
        # Handle various date formats
        if date_str.endswith('Z'):
            date_str = date_str[:-1] + '+00:00'
        return datetime.fromisoformat(date_str)
    except (ValueError, TypeError) as e:
        logger.warning(f"Failed to parse date '{date_str}': {e}")
        return None


def _extract_location_info(job_data: dict) -> tuple[Optional[str], bool, Optional[str]]:
    """Extract location information from Ashby job data."""
    # Check locationName field
    location_name = job_data.get('locationName')
    
    # Check for remote indicators
    is_remote = False
    remote_indicators = ['remote', 'distributed', 'anywhere', 'worldwide']
    
    if location_name:
        is_remote = any(indicator in location_name.lower() for indicator in remote_indicators)
    else:
        location_name = "Remote"
        is_remote = True
    
    # Extract candidate region from location constraints
    candidate_region = None
    location_constraint = job_data.get('locationConstraint')
    if location_constraint and not is_remote:
        candidate_region = location_constraint.get('displayName')
    
    return location_name, is_remote, candidate_region


def _extract_tags(job_data: dict) -> List[str]:
    """Extract tags from Ashby job data."""
    tags = []
    
    # Extract from department
    department = job_data.get('departmentName')
    if department:
        tags.append(department.lower().replace(' ', '-'))
    
    # Extract from employment type
    employment_type = job_data.get('employmentType')
    if employment_type:
        tags.append(employment_type.lower())
    
    # Extract from compensation tier if available
    compensation_tier = job_data.get('compensationTierSummary')
    if compensation_tier:
        tags.append('compensation-listed')
    
    return tags


def _parse_job(job_data: dict, company_name: str, org_url: str) -> Optional[Job]:
    """Parse Ashby job data to Job model."""
    try:
        # Required fields validation
        required_fields = ['id', 'title']
        for field in required_fields:
            if not job_data.get(field):
                logger.warning(f"Missing required field '{field}' in Ashby job")
                return None
        
        # Extract basic info
        job_id = job_data['id']
        title = job_data['title']
        
        # Build job URL
        job_url = f"{org_url}/jobs/{job_id}"
        
        # Extract location info
        location_name, is_remote, candidate_region = _extract_location_info(job_data)
        
        # Extract tags
        tags = _extract_tags(job_data)
        
        return Job(
            uid=Job.create_uid("ashby", job_id),
            source="ashby",
            platform_id=job_id,
            title=title,
            company=company_name,
            location=location_name,
            is_remote=is_remote,
            candidate_region=candidate_region,
            url=job_url,
            apply_url=job_url,  # Same as main URL
            description=job_data.get('descriptionHtml'),
            tags=tags,
            posted_at=_parse_date(job_data.get('publishedDate')),
        )
        
    except Exception as e:
        logger.error(f"Failed to parse Ashby job: {e}")
        return None


def fetch_jobs(
    organization_id: str,
    department_id: Optional[str] = None,
    location_id: Optional[str] = None,
    employment_type: Optional[str] = None,
    limit: int = 50,
    timeout: int = 30
) -> List[Job]:
    """Fetch jobs from Ashby API for a specific organization.
    
    Args:
        organization_id: Ashby organization ID (required)
        department_id: Department ID filter
        location_id: Location ID filter
        employment_type: Employment type filter (e.g., 'FullTime', 'Contract')
        limit: Maximum number of jobs
        timeout: Request timeout in seconds
        
    Returns:
        List of Job objects
        
    Raises:
        AshbyError: On API errors
        
    Note:
        Ashby requires organization-specific endpoints.
        Organization ID can be found in the company's Ashby careers page URL.
        URL format: https://jobs.ashbyhq.com/{organization_id}
    """
    
    if not organization_id:
        raise AshbyError("Organization ID is required for Ashby API")
    
    # Build API URL
    base_url = f"https://jobs.ashbyhq.com/{organization_id}"
    api_url = f"{base_url}/posting"
    
    params = {}
    if department_id:
        params['departmentId'] = department_id
    if location_id:
        params['locationId'] = location_id
    if employment_type:
        params['employmentType'] = employment_type
    
    session = _create_session()
    
    try:
        logger.info(f"Fetching jobs from Ashby for org {organization_id} (limit: {limit})")
        
        # First, get company info
        response = session.get(base_url, timeout=timeout)
        response.raise_for_status()
        
        # Extract company name from page (TODO: implement proper parsing)
        company_name = organization_id.replace('-', ' ').title()
        
        # Fetch jobs
        response = session.get(api_url, params=params, timeout=timeout)
        response.raise_for_status()
        
        data = response.json()
        
        # Ashby returns {postings: [...]} format
        jobs_data = data.get('postings', []) if isinstance(data, dict) else []
        
        # Limit results
        jobs_data = jobs_data[:limit]
        
        jobs = []
        for job_data in jobs_data:
            job = _parse_job(job_data, company_name, base_url)
            if job:
                jobs.append(job)
            else:
                logger.debug("Skipped malformed Ashby job")
        
        logger.info(f"Successfully fetched {len(jobs)} jobs from Ashby ({organization_id})")
        return jobs
        
    except requests.exceptions.Timeout:
        logger.error(f"Ashby API timeout after {timeout}s")
        raise AshbyError(f"Request timeout after {timeout}s")
    
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            logger.warning(f"Organization '{organization_id}' not found on Ashby")
            return []  # Return empty list instead of error
        logger.error(f"Ashby API HTTP error: {e}")
        raise AshbyError(f"HTTP error: {e}")
    
    except requests.exceptions.RequestException as e:
        logger.error(f"Ashby API request failed: {e}")
        raise AshbyError(f"Request failed: {e}")
    
    except (ValueError, KeyError) as e:
        logger.error(f"Ashby API response parsing failed: {e}")
        raise AshbyError(f"Response parsing failed: {e}")
    
    finally:
        session.close()


def fetch_jobs_by_company_url(
    company_url: str,
    **kwargs
) -> List[Job]:
    """Fetch jobs using full Ashby company URL.
    
    Args:
        company_url: Full Ashby careers URL (e.g., 'https://jobs.ashbyhq.com/company-name')
        **kwargs: Additional arguments passed to fetch_jobs
        
    Returns:
        List of Job objects
        
    Raises:
        AshbyError: If URL format is invalid
    """
    
    if not company_url.startswith('https://jobs.ashbyhq.com/'):
        raise AshbyError("Invalid Ashby URL format")
    
    # Extract organization ID from URL
    organization_id = company_url.replace('https://jobs.ashbyhq.com/', '').rstrip('/')
    
    if not organization_id:
        raise AshbyError("Could not extract organization ID from URL")
    
    return fetch_jobs(organization_id, **kwargs)


def fetch_jobs_multiple_organizations(
    organization_ids: List[str],
    **kwargs
) -> List[Job]:
    """Fetch jobs from multiple organizations via Ashby API.
    
    Args:
        organization_ids: List of Ashby organization IDs
        **kwargs: Additional arguments passed to fetch_jobs
        
    Returns:
        List of Job objects from all organizations
    """
    all_jobs = []
    
    for org_id in organization_ids:
        try:
            jobs = fetch_jobs(org_id, **kwargs)
            all_jobs.extend(jobs)
        except AshbyError as e:
            logger.warning(f"Failed to fetch jobs for {org_id}: {e}")
            continue
    
    logger.info(f"Fetched {len(all_jobs)} total jobs from {len(organization_ids)} organizations")
    return all_jobs


def get_common_organizations() -> List[str]:
    """Get list of organization IDs commonly using Ashby.
    
    Note:
        These are example organization IDs. In practice, you'd need to
        discover actual organization IDs from company career pages.
    """
    return [
        "anthropic", "openai", "supabase", "railway", "replit",
        "linear", "notion", "figma", "vercel", "planetscale",
        "neon", "inngest", "convex", "clerk", "upstash",
        "replicate", "modal", "runpod", "banana", "together"
    ]