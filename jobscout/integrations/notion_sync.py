"""Notion integration for syncing job applications."""

import logging
import os
import random
import time
from typing import Dict, Optional

import requests

from ..models import Job

logger = logging.getLogger(__name__)


class NotionSyncError(Exception):
    """Notion synchronization error."""


class NotionClient:
    """Resilient Notion client with rate limiting and retry logic."""
    
    def __init__(
        self,
        token: Optional[str] = None,
        database_id: Optional[str] = None,
        max_retries: int = 3,
        base_delay: float = 1.0
    ):
        """Initialize Notion client.
        
        Args:
            token: Notion integration token
            database_id: Target database ID
            max_retries: Maximum retry attempts
            base_delay: Base delay for exponential backoff
        """
        self.token = token or os.getenv("NOTION_TOKEN")
        self.database_id = database_id or os.getenv("NOTION_DB_ID")
        self.max_retries = max_retries
        self.base_delay = base_delay
        
        if not self.token:
            raise NotionSyncError("NOTION_TOKEN not configured")
        if not self.database_id:
            raise NotionSyncError("NOTION_DB_ID not configured")
        
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Notion-Version": "2022-06-28"
        }
        
        self.base_url = "https://api.notion.com/v1"
    
    def _make_request(
        self,
        method: str,
        url: str,
        json_data: Optional[Dict] = None,
        timeout: int = 30
    ) -> requests.Response:
        """Make HTTP request with retry logic and rate limiting.
        
        Args:
            method: HTTP method
            url: Request URL
            json_data: JSON payload
            timeout: Request timeout
            
        Returns:
            Response object
            
        Raises:
            NotionSyncError: On persistent failures
        """
        
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.request(
                    method=method,
                    url=url,
                    headers=self.headers,
                    json=json_data,
                    timeout=timeout
                )
                
                # Handle rate limiting
                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", 60))
                    jitter = random.uniform(0.1, 0.5)
                    wait_time = retry_after + jitter
                    
                    if attempt < self.max_retries:
                        logger.warning(
                            f"Rate limited by Notion API. Waiting {wait_time:.1f}s before retry {attempt + 1}/{self.max_retries}"
                        )
                        time.sleep(wait_time)
                        continue
                    else:
                        raise NotionSyncError("Rate limit exceeded after all retries")
                
                # Handle other client/server errors
                if response.status_code >= 400:
                    error_msg = f"Notion API error {response.status_code}: {response.text}"
                    
                    # Don't retry on client errors (400-499) except rate limits
                    if 400 <= response.status_code < 500 and response.status_code != 429:
                        raise NotionSyncError(error_msg)
                    
                    # Retry on server errors (500+)
                    if attempt < self.max_retries:
                        delay = self._calculate_backoff_delay(attempt)
                        logger.warning(f"Server error, retrying in {delay:.1f}s: {error_msg}")
                        time.sleep(delay)
                        continue
                    else:
                        raise NotionSyncError(error_msg)
                
                # Success
                return response
                
            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries:
                    delay = self._calculate_backoff_delay(attempt)
                    logger.warning(f"Network error, retrying in {delay:.1f}s: {e}")
                    time.sleep(delay)
                    continue
                else:
                    raise NotionSyncError(f"Network error after {self.max_retries} retries: {e}")
        
        raise NotionSyncError("Unexpected retry loop exit")
    
    def _calculate_backoff_delay(self, attempt: int) -> float:
        """Calculate exponential backoff delay with jitter.
        
        Args:
            attempt: Current attempt number (0-based)
            
        Returns:
            Delay in seconds
        """
        exponential_delay = self.base_delay * (2 ** attempt)
        jitter = random.uniform(0.1, 0.3) * exponential_delay
        return min(exponential_delay + jitter, 60.0)  # Cap at 60 seconds
    
    def create_page(self, properties: Dict) -> Dict:
        """Create a new page in the Notion database.
        
        Args:
            properties: Page properties dictionary
            
        Returns:
            Created page response
            
        Raises:
            NotionSyncError: On creation failure
        """
        
        payload = {
            "parent": {"database_id": self.database_id},
            "properties": properties
        }
        
        logger.info(f"Creating Notion page with properties: {list(properties.keys())}")
        
        response = self._make_request(
            method="POST",
            url=f"{self.base_url}/pages",
            json_data=payload
        )
        
        page_data = response.json()
        logger.info(f"Successfully created Notion page: {page_data.get('id')}")
        
        return page_data
    
    def update_page(self, page_id: str, properties: Dict) -> Dict:
        """Update an existing Notion page.
        
        Args:
            page_id: Page ID to update
            properties: Updated properties
            
        Returns:
            Updated page response
        """
        
        payload = {"properties": properties}
        
        response = self._make_request(
            method="PATCH",
            url=f"{self.base_url}/pages/{page_id}",
            json_data=payload
        )
        
        return response.json()
    
    def query_database(self, filter_criteria: Optional[Dict] = None) -> Dict:
        """Query the Notion database.
        
        Args:
            filter_criteria: Optional filter for the query
            
        Returns:
            Query results
        """
        
        payload = {}
        if filter_criteria:
            payload["filter"] = filter_criteria
        
        response = self._make_request(
            method="POST",
            url=f"{self.base_url}/databases/{self.database_id}/query",
            json_data=payload
        )
        
        return response.json()


def push_to_notion(job: Job, cover_letter: str, client: Optional[NotionClient] = None) -> bool:
    """Push job application to Notion database.
    
    Args:
        job: Job object with details
        cover_letter: Generated cover letter text
        client: Optional Notion client (will create if None)
        
    Returns:
        True if successful, False otherwise
    """
    
    try:
        # Create client if not provided
        if client is None:
            client = NotionClient()
        
        # Check if job already exists to avoid duplicates
        existing_page = _find_existing_job(client, job)
        if existing_page:
            logger.info(f"Job {job.uid} already exists in Notion database")
            return True
        
        # Prepare page properties
        properties = _build_job_properties(job, cover_letter)
        
        # Create the page
        page_data = client.create_page(properties)
        
        logger.info(f"Successfully pushed job {job.uid} to Notion: {page_data.get('id')}")
        return True
        
    except NotionSyncError as e:
        logger.error(f"Failed to push job {job.uid} to Notion: {e}")
        return False
    
    except Exception as e:
        logger.error(f"Unexpected error pushing job {job.uid} to Notion: {e}")
        return False


def _find_existing_job(client: NotionClient, job: Job) -> Optional[Dict]:
    """Check if job already exists in Notion database.
    
    Args:
        client: Notion client
        job: Job to check
        
    Returns:
        Existing page data if found, None otherwise
    """
    
    try:
        # Query by job URL (most unique identifier)
        filter_criteria = {
            "property": "URL",
            "url": {
                "equals": str(job.url)
            }
        }
        
        results = client.query_database(filter_criteria)
        
        if results.get("results"):
            return results["results"][0]
        
        return None
        
    except Exception as e:
        logger.warning(f"Failed to check for existing job {job.uid}: {e}")
        return None


def _build_job_properties(job: Job, cover_letter: str) -> Dict:
    """Build Notion page properties from job data.
    
    Args:
        job: Job object
        cover_letter: Cover letter text
        
    Returns:
        Properties dictionary for Notion page
    """
    
    properties = {
        "Job Title": {
            "title": [
                {
                    "text": {
                        "content": job.title
                    }
                }
            ]
        },
        "Company": {
            "rich_text": [
                {
                    "text": {
                        "content": job.company
                    }
                }
            ]
        },
        "Status": {
            "select": {
                "name": "Shortlisted"
            }
        },
        "URL": {
            "url": str(job.url)
        },
        "Location": {
            "rich_text": [
                {
                    "text": {
                        "content": job.location or "Remote"
                    }
                }
            ]
        },
        "Source": {
            "select": {
                "name": job.source.title()
            }
        }
    }
    
    # Add optional fields if available
    if job.description:
        properties["Description"] = {
            "rich_text": [
                {
                    "text": {
                        "content": job.description[:2000]  # Notion rich text limit
                    }
                }
            ]
        }
    
    if job.tags:
        properties["Tags"] = {
            "multi_select": [
                {"name": tag} for tag in job.tags[:10]  # Limit to 10 tags
            ]
        }
    
    if job.score is not None:
        properties["Fit Score"] = {
            "number": round(job.score, 3)
        }
    
    if job.fit_label:
        properties["Fit Label"] = {
            "select": {
                "name": job.fit_label.title()
            }
        }
    
    if job.apply_url:
        properties["Apply URL"] = {
            "url": str(job.apply_url)
        }
    
    if job.posted_at:
        properties["Posted Date"] = {
            "date": {
                "start": job.posted_at.isoformat()
            }
        }
    
    # Add cover letter as rich text (truncated if too long)
    if cover_letter:
        truncated_letter = cover_letter[:2000] if len(cover_letter) > 2000 else cover_letter
        properties["Cover Letter"] = {
            "rich_text": [
                {
                    "text": {
                        "content": truncated_letter
                    }
                }
            ]
        }
    
    # Add unique identifier
    properties["Job UID"] = {
        "rich_text": [
            {
                "text": {
                    "content": job.uid
                }
            }
        ]
    }
    
    return properties


def test_notion_connection(client: Optional[NotionClient] = None) -> bool:
    """Test Notion connection and database access.
    
    Args:
        client: Optional Notion client
        
    Returns:
        True if connection successful, False otherwise
    """
    
    try:
        if client is None:
            client = NotionClient()
        
        # Test by querying database (minimal request)
        results = client.query_database()
        
        logger.info("Notion connection test successful")
        return True
        
    except Exception as e:
        logger.error(f"Notion connection test failed: {e}")
        return False


def get_notion_stats(client: Optional[NotionClient] = None) -> Dict:
    """Get statistics about jobs in Notion database.
    
    Args:
        client: Optional Notion client
        
    Returns:
        Statistics dictionary
    """
    
    try:
        if client is None:
            client = NotionClient()
        
        results = client.query_database()
        pages = results.get("results", [])
        
        # Basic stats
        stats = {
            "total_jobs": len(pages),
            "by_status": {},
            "by_source": {},
            "by_company": {}
        }
        
        for page in pages:
            properties = page.get("properties", {})
            
            # Count by status
            status = properties.get("Status", {}).get("select", {}).get("name", "Unknown")
            stats["by_status"][status] = stats["by_status"].get(status, 0) + 1
            
            # Count by source
            source = properties.get("Source", {}).get("select", {}).get("name", "Unknown")
            stats["by_source"][source] = stats["by_source"].get(source, 0) + 1
            
            # Count by company
            company_prop = properties.get("Company", {}).get("rich_text", [])
            company = company_prop[0].get("text", {}).get("content", "Unknown") if company_prop else "Unknown"
            stats["by_company"][company] = stats["by_company"].get(company, 0) + 1
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to get Notion stats: {e}")
        return {"error": str(e)}