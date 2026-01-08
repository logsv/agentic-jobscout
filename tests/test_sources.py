"""Tests for job sources."""

import json
from datetime import datetime
from unittest.mock import Mock, patch

import pytest
import requests

from jobscout.models import Job
from jobscout.sources import ashby, greenhouse, lever, remoteok, remotive


class TestRemotive:
    """Test Remotive job source."""
    
    @patch('jobscout.sources.remotive.requests.Session.get')
    def test_fetch_jobs_success(self, mock_get):
        """Test successful job fetching from Remotive."""
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "jobs": [
                {
                    "id": 12345,
                    "title": "Senior Python Developer",
                    "company_name": "Test Company",
                    "url": "https://remotive.io/remote-jobs/12345",
                    "category": "software-dev",
                    "job_type": "full-time",
                    "candidate_required_location": "Worldwide",
                    "publication_date": "2024-01-15T10:00:00Z",
                    "description": "Great job opportunity"
                }
            ]
        }
        mock_get.return_value = mock_response
        
        jobs = remotive.fetch_jobs(limit=10)
        
        assert len(jobs) == 1
        job = jobs[0]
        assert job.uid == "remotive_12345"
        assert job.source == "remotive"
        assert job.title == "Senior Python Developer"
        assert job.company == "Test Company"
        assert job.is_remote is True
        assert "software-dev" in job.tags
        assert job.posted_at is not None
    
    @patch('jobscout.sources.remotive.requests.Session.get')
    def test_fetch_jobs_malformed_entry(self, mock_get):
        """Test handling of malformed job entries."""
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "jobs": [
                {"id": 1, "title": "Valid Job", "company_name": "Test Co", "url": "https://test.com"},
                {"id": 2},  # Missing required fields
                {"title": "No ID", "company_name": "Test Co", "url": "https://test.com"},
            ]
        }
        mock_get.return_value = mock_response
        
        jobs = remotive.fetch_jobs()
        
        # Should only return valid job
        assert len(jobs) == 1
        assert jobs[0].title == "Valid Job"
    
    @patch('jobscout.sources.remotive.requests.Session.get')
    def test_fetch_jobs_timeout(self, mock_get):
        """Test timeout handling."""
        mock_get.side_effect = requests.exceptions.Timeout()
        
        with pytest.raises(remotive.RemotiveError, match="Request timeout"):
            remotive.fetch_jobs(timeout=1)
    
    @patch('jobscout.sources.remotive.requests.Session.get')
    def test_fetch_jobs_http_error(self, mock_get):
        """Test HTTP error handling."""
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("404 Not Found")
        mock_get.return_value = mock_response
        
        with pytest.raises(remotive.RemotiveError, match="HTTP error"):
            remotive.fetch_jobs()


class TestRemoteOK:
    """Test RemoteOK job source."""
    
    @patch('jobscout.sources.remoteok.time.sleep')  # Mock sleep for testing
    @patch('jobscout.sources.remoteok.requests.Session.get')
    def test_fetch_jobs_success(self, mock_get, mock_sleep):
        """Test successful job fetching from RemoteOK."""
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = [
            {"legal": "metadata"},  # First element is metadata
            {
                "id": "abc123",
                "position": "Backend Engineer", 
                "company": "Remote Corp",
                "location": "🌎",
                "date": 1705320000,  # Unix timestamp
                "description": "Remote backend role",
                "python": True,
                "react": True
            }
        ]
        mock_get.return_value = mock_response
        
        jobs = remoteok.fetch_jobs(limit=10)
        
        assert len(jobs) == 1
        job = jobs[0]
        assert job.uid == "remoteok_abc123"
        assert job.source == "remoteok"
        assert job.title == "Backend Engineer"
        assert job.company == "Remote Corp"
        assert job.location == "Remote"
        assert job.is_remote is True
        assert "python" in job.tags
        assert "react" in job.tags
    
    @patch('jobscout.sources.remoteok.time.sleep')
    @patch('jobscout.sources.remoteok.requests.Session.get')
    def test_fetch_jobs_with_tags(self, mock_get, mock_sleep):
        """Test fetching jobs with tag filters."""
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = [
            {"legal": "metadata"},
            {"id": "xyz789", "position": "Python Dev", "company": "Test Co"}
        ]
        mock_get.return_value = mock_response
        
        jobs = remoteok.fetch_jobs(tags=["python", "react"])
        
        # Verify correct URL was called
        mock_get.assert_called_once()
        call_args = mock_get.call_args
        assert "python+react" in call_args[0][0]
    
    @patch('jobscout.sources.remoteok.time.sleep')
    @patch('jobscout.sources.remoteok.requests.Session.get')
    def test_fetch_jobs_rate_limit(self, mock_get, mock_sleep):
        """Test rate limit handling."""
        mock_response = Mock()
        error = requests.exceptions.HTTPError()
        error.response = mock_response
        mock_response.status_code = 429
        mock_response.raise_for_status.side_effect = error
        mock_get.return_value = mock_response
        
        with pytest.raises(remoteok.RemoteOKError, match="Rate limit exceeded"):
            remoteok.fetch_jobs()


class TestLever:
    """Test Lever job source."""
    
    @patch('jobscout.sources.lever.requests.Session.get')
    def test_fetch_jobs_success(self, mock_get):
        """Test successful job fetching from Lever."""
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = [
            {
                "id": "lever123",
                "text": "Software Engineer",
                "hostedUrl": "https://jobs.lever.co/test-company/lever123",
                "applyUrl": "https://jobs.lever.co/test-company/lever123/apply",
                "createdAt": 1705320000000,  # Millisecond timestamp
                "categories": {
                    "team": "Engineering",
                    "department": "Backend",
                    "level": "Senior"
                },
                "workplaceType": "remote"
            }
        ]
        mock_get.return_value = mock_response
        
        jobs = lever.fetch_jobs("test-company")
        
        assert len(jobs) == 1
        job = jobs[0]
        assert job.uid == "lever_lever123"
        assert job.source == "lever"
        assert job.title == "Software Engineer"
        assert job.company == "test-company"
        assert job.is_remote is True
        assert "engineering" in job.tags
        assert "backend" in job.tags
        assert "senior" in job.tags
    
    @patch('jobscout.sources.lever.requests.Session.get')
    def test_fetch_jobs_company_not_found(self, mock_get):
        """Test handling of non-existent company."""
        mock_response = Mock()
        error = requests.exceptions.HTTPError()
        error.response = mock_response
        mock_response.status_code = 404
        mock_response.raise_for_status.side_effect = error
        mock_get.return_value = mock_response
        
        # Should return empty list, not raise error
        jobs = lever.fetch_jobs("nonexistent-company")
        assert jobs == []
    
    def test_fetch_jobs_multiple_companies(self):
        """Test fetching from multiple companies."""
        with patch('jobscout.sources.lever.fetch_jobs') as mock_fetch:
            mock_fetch.side_effect = [
                [Job(uid="job1", source="lever", title="Job 1", company="Company A", url="https://test.com")],
                [],  # Empty result for second company
                [Job(uid="job2", source="lever", title="Job 2", company="Company C", url="https://test.com")]
            ]
            
            jobs = lever.fetch_jobs_multiple_companies(["company-a", "company-b", "company-c"])
            
            assert len(jobs) == 2
            assert jobs[0].uid == "job1"
            assert jobs[1].uid == "job2"


class TestGreenhouse:
    """Test Greenhouse job source."""
    
    @patch('jobscout.sources.greenhouse.requests.Session.get')
    def test_fetch_jobs_success(self, mock_get):
        """Test successful job fetching from Greenhouse."""
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "jobs": [
                {
                    "id": 456789,
                    "title": "Full Stack Engineer",
                    "absolute_url": "https://boards.greenhouse.io/test-company/jobs/456789",
                    "updated_at": "2024-01-15T10:00:00Z",
                    "offices": [
                        {"name": "San Francisco", "location": {"name": "California"}}
                    ],
                    "departments": [
                        {"name": "Engineering"}
                    ],
                    "content": "Join our engineering team"
                }
            ]
        }
        mock_get.return_value = mock_response
        
        jobs = greenhouse.fetch_jobs("test-company")
        
        assert len(jobs) == 1
        job = jobs[0]
        assert job.uid == "greenhouse_456789"
        assert job.source == "greenhouse"
        assert job.title == "Full Stack Engineer"
        assert job.company == "test-company"
        assert job.location == "San Francisco"
        assert "engineering" in job.tags
    
    @patch('jobscout.sources.greenhouse.requests.Session.get')
    def test_fetch_departments(self, mock_get):
        """Test fetching departments."""
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "departments": [
                {"id": 1, "name": "Engineering"},
                {"id": 2, "name": "Product"}
            ]
        }
        mock_get.return_value = mock_response
        
        departments = greenhouse.fetch_departments("test-company")
        
        assert len(departments) == 2
        assert departments[0]["name"] == "Engineering"


class TestAshby:
    """Test Ashby job source."""
    
    @patch('jobscout.sources.ashby.requests.Session.get')
    def test_fetch_jobs_success(self, mock_get):
        """Test successful job fetching from Ashby."""
        # Mock company page response
        company_response = Mock()
        company_response.raise_for_status.return_value = None
        
        # Mock jobs API response
        jobs_response = Mock()
        jobs_response.raise_for_status.return_value = None
        jobs_response.json.return_value = {
            "postings": [
                {
                    "id": "ashby789",
                    "title": "ML Engineer",
                    "locationName": "Remote",
                    "departmentName": "AI Research",
                    "employmentType": "FullTime",
                    "publishedDate": "2024-01-15T10:00:00Z",
                    "descriptionHtml": "<p>Work on cutting-edge AI</p>",
                    "compensationTierSummary": "$150k-200k"
                }
            ]
        }
        
        mock_get.side_effect = [company_response, jobs_response]
        
        jobs = ashby.fetch_jobs("test-org")
        
        assert len(jobs) == 1
        job = jobs[0]
        assert job.uid == "ashby_ashby789"
        assert job.source == "ashby"
        assert job.title == "ML Engineer"
        assert job.company == "Test Org"
        assert job.is_remote is True
        assert "ai-research" in job.tags
        assert "fulltime" in job.tags
        assert "compensation-listed" in job.tags
    
    def test_fetch_jobs_by_company_url(self):
        """Test fetching jobs using company URL."""
        with patch('jobscout.sources.ashby.fetch_jobs') as mock_fetch:
            mock_fetch.return_value = [
                Job(uid="test", source="ashby", title="Test Job", company="Test", url="https://test.com")
            ]
            
            jobs = ashby.fetch_jobs_by_company_url("https://jobs.ashbyhq.com/test-company")
            
            mock_fetch.assert_called_once_with("test-company")
            assert len(jobs) == 1
    
    def test_fetch_jobs_by_company_url_invalid(self):
        """Test invalid URL handling."""
        with pytest.raises(ashby.AshbyError, match="Invalid Ashby URL format"):
            ashby.fetch_jobs_by_company_url("https://invalid-url.com")


class TestDateParsing:
    """Test date parsing across different sources."""
    
    def test_remotive_date_parsing(self):
        """Test Remotive date parsing."""
        # Test ISO format with Z
        result = remotive._parse_date("2024-01-15T10:00:00Z")
        assert result is not None
        assert result.year == 2024
        
        # Test None input
        assert remotive._parse_date(None) is None
        
        # Test invalid format
        assert remotive._parse_date("invalid-date") is None
    
    def test_remoteok_date_parsing(self):
        """Test RemoteOK timestamp parsing."""
        # Test valid timestamp
        result = remoteok._parse_date(1705320000)
        assert result is not None
        assert result.year == 2024
        
        # Test None input
        assert remoteok._parse_date(None) is None
        
        # Test invalid timestamp
        assert remoteok._parse_date("not-a-number") is None
    
    def test_lever_date_parsing(self):
        """Test Lever millisecond timestamp parsing."""
        # Test valid millisecond timestamp
        result = lever._parse_date(1705320000000)
        assert result is not None
        assert result.year == 2024
        
        # Test None input
        assert lever._parse_date(None) is None


class TestLocationParsing:
    """Test location parsing and remote detection."""
    
    def test_remoteok_location_normalization(self):
        """Test RemoteOK location normalization."""
        # Test remote indicators
        location, is_remote, region = remoteok._normalize_location("🌎")
        assert location == "Remote"
        assert is_remote is True
        
        location, is_remote, region = remoteok._normalize_location("San Francisco")
        assert location == "San Francisco"
        assert is_remote is False
        
        # Test None input
        location, is_remote, region = remoteok._normalize_location(None)
        assert location == "Remote"
        assert is_remote is True
    
    def test_remoteok_tag_parsing(self):
        """Test RemoteOK tag extraction."""
        job_data = {
            "python": True,
            "javascript": False,
            "react": True,
            "nonexistent_tag": True,
            "tags": ["custom-tag"]
        }
        
        tags = remoteok._parse_tags(job_data)
        assert "python" in tags
        assert "react" in tags
        assert "custom-tag" in tags
        assert "javascript" not in tags  # False value should be excluded
        assert len(set(tags)) == len(tags)  # No duplicates