"""Job filtering functions."""

import logging
import re
from typing import List

from .models import Job

logger = logging.getLogger(__name__)


def india_remote_ok(job: Job) -> bool:
    """Check if job is suitable for candidates in India.
    
    Uses keyword heuristics and remote status to determine if a job
    is accessible to candidates based in India.
    
    Args:
        job: Job object to evaluate
        
    Returns:
        True if job is India-friendly, False otherwise
    """
    
    # If explicitly marked as remote, likely accessible from India
    if job.is_remote:
        return True
    
    # Check location field for India-friendly indicators
    if job.location:
        location_lower = job.location.lower()
        
        # Positive indicators for India accessibility
        india_positive_keywords = [
            "india", "mumbai", "bangalore", "delhi", "pune", "hyderabad",
            "chennai", "kolkata", "gurgaon", "noida", "worldwide", "global",
            "remote", "anywhere", "distributed", "work from home", "wfh",
            "timezone flexible", "async", "asynchronous"
        ]
        
        for keyword in india_positive_keywords:
            if keyword in location_lower:
                return True
        
        # Negative indicators (US/EU only positions)
        restrictive_keywords = [
            "us only", "usa only", "united states only", "american only",
            "eu only", "europe only", "european only", "uk only",
            "must be located in", "local candidates only", "no visa",
            "no sponsorship", "citizen only", "resident only"
        ]
        
        for keyword in restrictive_keywords:
            if keyword in location_lower:
                return False
    
    # Check candidate region restrictions
    if job.candidate_region:
        region_lower = job.candidate_region.lower()
        
        # India-friendly regions
        india_friendly_regions = [
            "india", "asia", "asia pacific", "apac", "south asia",
            "worldwide", "global", "international", "any"
        ]
        
        for region in india_friendly_regions:
            if region in region_lower:
                return True
        
        # Restrictive regions
        restrictive_regions = [
            "north america", "usa", "united states", "canada",
            "europe", "eu", "european union", "uk", "united kingdom"
        ]
        
        for region in restrictive_regions:
            if region in region_lower:
                return False
    
    # Check job title and description for timezone/location hints
    combined_text = f"{job.title} {job.description or ''}".lower()
    
    # Timezone flexibility indicators
    timezone_flexible_keywords = [
        "flexible timezone", "any timezone", "timezone agnostic",
        "overlap with", "few hours overlap", "async communication"
    ]
    
    for keyword in timezone_flexible_keywords:
        if keyword in combined_text:
            return True
    
    # Specific timezone restrictions that exclude India
    restrictive_timezone_keywords = [
        "pst only", "est only", "cet only", "utc-", "utc+0",
        "european timezone", "american timezone", "us timezone"
    ]
    
    for keyword in restrictive_timezone_keywords:
        if keyword in combined_text:
            return False
    
    # Check for visa sponsorship mentions
    visa_keywords = [
        "visa sponsorship", "work authorization", "eligible to work",
        "h1b", "green card", "citizen", "permanent resident"
    ]
    
    visa_text_found = any(keyword in combined_text for keyword in visa_keywords)
    if visa_text_found:
        # If visa requirements mentioned, likely restrictive
        return False
    
    # Default: if remote or no clear restrictions, consider India-friendly
    return job.is_remote


def filter_by_experience_level(jobs: List[Job], levels: List[str]) -> List[Job]:
    """Filter jobs by experience level keywords.
    
    Args:
        jobs: List of jobs to filter
        levels: Experience levels to include (e.g., ['senior', 'lead', 'staff'])
        
    Returns:
        Filtered list of jobs
    """
    
    if not levels:
        return jobs
    
    levels_lower = [level.lower() for level in levels]
    filtered_jobs = []
    
    for job in jobs:
        job_text = f"{job.title} {job.description or ''}".lower()
        
        if any(level in job_text for level in levels_lower):
            filtered_jobs.append(job)
    
    return filtered_jobs


def filter_by_technologies(jobs: List[Job], technologies: List[str]) -> List[Job]:
    """Filter jobs by required technologies.
    
    Args:
        jobs: List of jobs to filter
        technologies: Technology keywords to match
        
    Returns:
        Filtered list of jobs
    """
    
    if not technologies:
        return jobs
    
    tech_lower = [tech.lower() for tech in technologies]
    filtered_jobs = []
    
    for job in jobs:
        # Check title, description, and tags
        job_text = f"{job.title} {job.description or ''} {' '.join(job.tags)}".lower()
        
        # Remove special characters for better matching
        job_text = re.sub(r'[^\w\s]', ' ', job_text)
        
        if any(tech in job_text for tech in tech_lower):
            filtered_jobs.append(job)
    
    return filtered_jobs


def filter_by_company_size(jobs: List[Job], size_indicators: List[str]) -> List[Job]:
    """Filter jobs by company size indicators.
    
    Args:
        jobs: List of jobs to filter
        size_indicators: Size keywords (e.g., ['startup', 'enterprise', 'scale-up'])
        
    Returns:
        Filtered list of jobs
    """
    
    if not size_indicators:
        return jobs
    
    size_keywords = {
        'startup': ['startup', 'early stage', 'seed', 'series a', 'founding team'],
        'scale-up': ['scale-up', 'scaling', 'series b', 'series c', 'growth stage'],
        'enterprise': ['enterprise', 'fortune', 'multinational', 'global company', 'established'],
        'big-tech': ['faang', 'big tech', 'google', 'amazon', 'facebook', 'apple', 'netflix', 'microsoft']
    }
    
    filtered_jobs = []
    
    for job in jobs:
        job_text = f"{job.company} {job.description or ''}".lower()
        
        for size_indicator in size_indicators:
            if size_indicator.lower() in size_keywords:
                keywords = size_keywords[size_indicator.lower()]
                if any(keyword in job_text for keyword in keywords):
                    filtered_jobs.append(job)
                    break
    
    return filtered_jobs


def filter_by_salary_range(jobs: List[Job], min_salary: int, max_salary: int) -> List[Job]:
    """Filter jobs by salary mentions in description.
    
    Args:
        jobs: List of jobs to filter
        min_salary: Minimum acceptable salary
        max_salary: Maximum acceptable salary
        
    Returns:
        Filtered list of jobs
    """
    
    filtered_jobs = []
    
    # Salary pattern matching (basic implementation)
    salary_patterns = [
        r'\$(\d{1,3}(?:,\d{3})*(?:k|K)?)',  # $100k, $100,000
        r'(\d{1,3}(?:,\d{3})*(?:k|K)?) USD',  # 100k USD
        r'salary.*?(\d{1,3}(?:,\d{3})*)',  # salary 100000
    ]
    
    for job in jobs:
        if not job.description:
            # If no description, can't filter by salary
            filtered_jobs.append(job)
            continue
        
        description = job.description
        salary_found = False
        
        for pattern in salary_patterns:
            matches = re.findall(pattern, description, re.IGNORECASE)
            
            for match in matches:
                try:
                    # Parse salary value
                    salary_str = match.replace(',', '').replace('k', '000').replace('K', '000')
                    salary_value = int(salary_str)
                    
                    if min_salary <= salary_value <= max_salary:
                        salary_found = True
                        break
                except (ValueError, TypeError):
                    continue
            
            if salary_found:
                break
        
        if salary_found or not any(re.search(pattern, description, re.IGNORECASE) for pattern in salary_patterns):
            # Include job if salary matches or no salary mentioned
            filtered_jobs.append(job)
    
    return filtered_jobs


def has_keyword_exclusions(job: Job, exclusions: List[str]) -> bool:
    """Check if job contains any excluded keywords.
    
    Args:
        job: Job to check
        exclusions: List of keywords to exclude
        
    Returns:
        True if job should be excluded, False otherwise
    """
    
    if not exclusions:
        return False
    
    job_text = f"{job.title} {job.description or ''} {job.company}".lower()
    exclusions_lower = [exc.lower() for exc in exclusions]
    
    return any(exclusion in job_text for exclusion in exclusions_lower)


def apply_custom_filters(
    jobs: List[Job],
    experience_levels: List[str] = None,
    technologies: List[str] = None,
    company_sizes: List[str] = None,
    min_salary: int = None,
    max_salary: int = None,
    exclusions: List[str] = None,
    india_only: bool = True
) -> List[Job]:
    """Apply multiple filters to job list.
    
    Args:
        jobs: List of jobs to filter
        experience_levels: Experience levels to include
        technologies: Required technologies
        company_sizes: Company size preferences
        min_salary: Minimum salary requirement
        max_salary: Maximum salary requirement
        exclusions: Keywords to exclude
        india_only: Only include India-friendly jobs
        
    Returns:
        Filtered list of jobs
    """
    
    filtered_jobs = jobs
    
    # Apply India remote filter
    if india_only:
        filtered_jobs = [job for job in filtered_jobs if india_remote_ok(job)]
    
    # Apply experience level filter
    if experience_levels:
        filtered_jobs = filter_by_experience_level(filtered_jobs, experience_levels)
    
    # Apply technology filter
    if technologies:
        filtered_jobs = filter_by_technologies(filtered_jobs, technologies)
    
    # Apply company size filter
    if company_sizes:
        filtered_jobs = filter_by_company_size(filtered_jobs, company_sizes)
    
    # Apply salary filter
    if min_salary is not None and max_salary is not None:
        filtered_jobs = filter_by_salary_range(filtered_jobs, min_salary, max_salary)
    
    # Apply exclusions
    if exclusions:
        filtered_jobs = [job for job in filtered_jobs if not has_keyword_exclusions(job, exclusions)]
    
    logger.info(f"Applied filters: {len(jobs)} -> {len(filtered_jobs)} jobs")
    return filtered_jobs