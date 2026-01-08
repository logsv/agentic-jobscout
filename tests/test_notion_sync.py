"""Tests for Notion integration."""

import os
import time
from unittest.mock import Mock, patch

import pytest
import requests

from jobscout.integrations.notion_sync import (
    NotionClient,
    NotionSyncError,
    get_notion_stats,
    push_to_notion,
    test_notion_connection,
)
from jobscout.models import Job


@pytest.fixture
def sample_job():
    """Create sample job for testing."""
    return Job(
        uid="test_job_123",
        source="remotive",
        platform_id="123",
        title="Senior Python Developer",
        company="TechCorp",
        location="Remote",
        is_remote=True,
        url="https://example.com/job",
        apply_url="https://example.com/apply",
        description="Python developer with Django experience",
        tags=["python", "django", "remote"],
        score=0.85,
        fit_label="good"
    )


@pytest.fixture
def mock_notion_client():
    """Mock Notion client for testing."""
    client = Mock(spec=NotionClient)
    client.create_page.return_value = {"id": "page_123", "url": "https://notion.so/page_123"}
    client.query_database.return_value = {"results": [], "has_more": False}
    return client


@pytest.fixture
def sample_cover_letter():
    """Sample cover letter text."""
    return """Dear Hiring Manager,

I am excited to apply for the Senior Python Developer position at TechCorp. 
With my experience in Python and Django, I believe I would be a great fit for your team.

Thank you for your consideration.

Best regards,"""


class TestNotionClient:
    """Test NotionClient class."""
    
    def test_notion_client_init_with_env_vars(self):
        """Test client initialization with environment variables."""
        with patch.dict(os.environ, {"NOTION_TOKEN": "test_token", "NOTION_DB_ID": "test_db"}):
            client = NotionClient()
            assert client.token == "test_token"
            assert client.database_id == "test_db"
            assert client.max_retries == 3
            assert client.base_delay == 1.0
    
    def test_notion_client_init_with_params(self):
        """Test client initialization with explicit parameters."""
        client = NotionClient(
            token="param_token",
            database_id="param_db",
            max_retries=5,
            base_delay=2.0
        )
        assert client.token == "param_token"
        assert client.database_id == "param_db"
        assert client.max_retries == 5
        assert client.base_delay == 2.0
    
    def test_notion_client_missing_token(self):
        """Test client initialization without token."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(NotionSyncError, match="NOTION_TOKEN not configured"):
                NotionClient()
    
    def test_notion_client_missing_database_id(self):
        """Test client initialization without database ID."""
        with patch.dict(os.environ, {"NOTION_TOKEN": "test_token"}, clear=True):
            with pytest.raises(NotionSyncError, match="NOTION_DB_ID not configured"):
                NotionClient()
    
    def test_calculate_backoff_delay(self):
        """Test exponential backoff calculation."""
        client = NotionClient(token="test", database_id="test", base_delay=1.0)
        
        # Test delays increase exponentially
        delay_0 = client._calculate_backoff_delay(0)
        delay_1 = client._calculate_backoff_delay(1)
        delay_2 = client._calculate_backoff_delay(2)
        
        # Should be roughly: 1s, 2s, 4s (plus jitter)
        assert 1.0 <= delay_0 <= 2.0
        assert 2.0 <= delay_1 <= 3.0
        assert 4.0 <= delay_2 <= 6.0
        
        # Test delay cap at 60 seconds
        delay_large = client._calculate_backoff_delay(10)
        assert delay_large <= 60.0


class TestNotionClientRequests:
    """Test NotionClient HTTP request handling."""
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    def test_make_request_success(self, mock_request):
        """Test successful request."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"success": True}
        mock_request.return_value = mock_response
        
        client = NotionClient(token="test", database_id="test")
        response = client._make_request("GET", "https://api.notion.com/v1/test")
        
        assert response.status_code == 200
        mock_request.assert_called_once()
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    @patch('jobscout.integrations.notion_sync.time.sleep')
    def test_make_request_rate_limited(self, mock_sleep, mock_request):
        """Test request with rate limiting."""
        # First call returns 429, second succeeds
        rate_limited_response = Mock()
        rate_limited_response.status_code = 429
        rate_limited_response.headers = {"Retry-After": "60"}
        
        success_response = Mock()
        success_response.status_code = 200
        success_response.json.return_value = {"success": True}
        
        mock_request.side_effect = [rate_limited_response, success_response]
        
        client = NotionClient(token="test", database_id="test", max_retries=3)
        response = client._make_request("GET", "https://api.notion.com/v1/test")
        
        assert response.status_code == 200
        assert mock_request.call_count == 2
        mock_sleep.assert_called_once()
        
        # Check that sleep was called with approximately 60 + jitter seconds
        sleep_time = mock_sleep.call_args[0][0]
        assert 60.1 <= sleep_time <= 60.5
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    def test_make_request_rate_limited_exhausted(self, mock_request):
        """Test request that exceeds rate limit retries."""
        mock_response = Mock()
        mock_response.status_code = 429
        mock_response.headers = {"Retry-After": "60"}
        mock_request.return_value = mock_response
        
        client = NotionClient(token="test", database_id="test", max_retries=2)
        
        with pytest.raises(NotionSyncError, match="Rate limit exceeded"):
            client._make_request("GET", "https://api.notion.com/v1/test")
        
        assert mock_request.call_count == 3  # Initial + 2 retries
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    @patch('jobscout.integrations.notion_sync.time.sleep')
    def test_make_request_server_error_retry(self, mock_sleep, mock_request):
        """Test request with server error and retry."""
        # First call returns 500, second succeeds
        server_error_response = Mock()
        server_error_response.status_code = 500
        server_error_response.text = "Internal Server Error"
        
        success_response = Mock()
        success_response.status_code = 200
        
        mock_request.side_effect = [server_error_response, success_response]
        
        client = NotionClient(token="test", database_id="test")
        response = client._make_request("GET", "https://api.notion.com/v1/test")
        
        assert response.status_code == 200
        assert mock_request.call_count == 2
        mock_sleep.assert_called_once()
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    def test_make_request_client_error_no_retry(self, mock_request):
        """Test request with client error (no retry)."""
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.text = "Bad Request"
        mock_request.return_value = mock_response
        
        client = NotionClient(token="test", database_id="test")
        
        with pytest.raises(NotionSyncError, match="Notion API error 400"):
            client._make_request("GET", "https://api.notion.com/v1/test")
        
        assert mock_request.call_count == 1  # No retries
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    def test_make_request_network_error(self, mock_request):
        """Test request with network error."""
        mock_request.side_effect = requests.exceptions.RequestException("Connection failed")
        
        client = NotionClient(token="test", database_id="test", max_retries=1)
        
        with pytest.raises(NotionSyncError, match="Network error after 1 retries"):
            client._make_request("GET", "https://api.notion.com/v1/test")
        
        assert mock_request.call_count == 2  # Initial + 1 retry


class TestNotionClientOperations:
    """Test NotionClient database operations."""
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    def test_create_page(self, mock_request):
        """Test page creation."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": "page_123", "url": "https://notion.so/page_123"}
        mock_request.return_value = mock_response
        
        client = NotionClient(token="test", database_id="test_db")
        properties = {"Title": {"title": [{"text": {"content": "Test Page"}}]}}
        
        result = client.create_page(properties)
        
        assert result["id"] == "page_123"
        mock_request.assert_called_once()
        
        # Check request payload
        call_args = mock_request.call_args
        assert call_args[1]["json"]["parent"]["database_id"] == "test_db"
        assert call_args[1]["json"]["properties"] == properties
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    def test_update_page(self, mock_request):
        """Test page update."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": "page_123"}
        mock_request.return_value = mock_response
        
        client = NotionClient(token="test", database_id="test_db")
        properties = {"Title": {"title": [{"text": {"content": "Updated Title"}}]}}
        
        result = client.update_page("page_123", properties)
        
        assert result["id"] == "page_123"
        mock_request.assert_called_once()
        
        # Check request URL and payload
        call_args = mock_request.call_args
        assert "pages/page_123" in call_args[1]["url"]
        assert call_args[1]["json"]["properties"] == properties
    
    @patch('jobscout.integrations.notion_sync.requests.request')
    def test_query_database(self, mock_request):
        """Test database query."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "results": [{"id": "page_1"}, {"id": "page_2"}],
            "has_more": False
        }
        mock_request.return_value = mock_response
        
        client = NotionClient(token="test", database_id="test_db")
        filter_criteria = {"property": "Status", "select": {"equals": "Done"}}
        
        result = client.query_database(filter_criteria)
        
        assert len(result["results"]) == 2
        mock_request.assert_called_once()
        
        # Check request payload
        call_args = mock_request.call_args
        assert "databases/test_db/query" in call_args[1]["url"]
        assert call_args[1]["json"]["filter"] == filter_criteria


class TestPushToNotion:
    """Test push_to_notion function."""
    
    def test_push_to_notion_success(self, sample_job, sample_cover_letter, mock_notion_client):
        """Test successful push to Notion."""
        # Mock no existing job found
        mock_notion_client.query_database.return_value = {"results": []}
        
        result = push_to_notion(sample_job, sample_cover_letter, mock_notion_client)
        
        assert result is True
        mock_notion_client.create_page.assert_called_once()
        
        # Check that properties were built correctly
        call_args = mock_notion_client.create_page.call_args[0][0]
        assert call_args["Job Title"]["title"][0]["text"]["content"] == "Senior Python Developer"
        assert call_args["Company"]["rich_text"][0]["text"]["content"] == "TechCorp"
        assert call_args["Status"]["select"]["name"] == "Shortlisted"
        assert call_args["URL"]["url"] == "https://example.com/job"
    
    def test_push_to_notion_existing_job(self, sample_job, sample_cover_letter, mock_notion_client):
        """Test push when job already exists."""
        # Mock existing job found
        mock_notion_client.query_database.return_value = {
            "results": [{"id": "existing_page"}]
        }
        
        result = push_to_notion(sample_job, sample_cover_letter, mock_notion_client)
        
        assert result is True
        mock_notion_client.create_page.assert_not_called()  # Should not create new page
    
    def test_push_to_notion_client_error(self, sample_job, sample_cover_letter, mock_notion_client):
        """Test push with client error."""
        mock_notion_client.query_database.return_value = {"results": []}
        mock_notion_client.create_page.side_effect = NotionSyncError("API Error")
        
        result = push_to_notion(sample_job, sample_cover_letter, mock_notion_client)
        
        assert result is False
    
    @patch('jobscout.integrations.notion_sync.NotionClient')
    def test_push_to_notion_auto_create_client(self, mock_client_class, sample_job, sample_cover_letter):
        """Test push with auto-created client."""
        mock_client = Mock()
        mock_client.query_database.return_value = {"results": []}
        mock_client.create_page.return_value = {"id": "page_123"}
        mock_client_class.return_value = mock_client
        
        result = push_to_notion(sample_job, sample_cover_letter)
        
        assert result is True
        mock_client_class.assert_called_once()
        mock_client.create_page.assert_called_once()
    
    @patch('jobscout.integrations.notion_sync.NotionClient')
    def test_push_to_notion_client_creation_error(self, mock_client_class, sample_job, sample_cover_letter):
        """Test push when client creation fails."""
        mock_client_class.side_effect = NotionSyncError("Missing token")
        
        result = push_to_notion(sample_job, sample_cover_letter)
        
        assert result is False


class TestBuildJobProperties:
    """Test job property building."""
    
    def test_build_job_properties_complete(self, sample_job, sample_cover_letter):
        """Test building properties with all job fields."""
        from jobscout.integrations.notion_sync import _build_job_properties
        
        properties = _build_job_properties(sample_job, sample_cover_letter)
        
        # Check required fields
        assert properties["Job Title"]["title"][0]["text"]["content"] == "Senior Python Developer"
        assert properties["Company"]["rich_text"][0]["text"]["content"] == "TechCorp"
        assert properties["Status"]["select"]["name"] == "Shortlisted"
        assert properties["URL"]["url"] == "https://example.com/job"
        assert properties["Location"]["rich_text"][0]["text"]["content"] == "Remote"
        assert properties["Source"]["select"]["name"] == "Remotive"
        
        # Check optional fields
        assert properties["Description"]["rich_text"][0]["text"]["content"] == "Python developer with Django experience"
        assert len(properties["Tags"]["multi_select"]) == 3
        assert properties["Tags"]["multi_select"][0]["name"] == "python"
        assert properties["Fit Score"]["number"] == 0.85
        assert properties["Fit Label"]["select"]["name"] == "Good"
        assert properties["Apply URL"]["url"] == "https://example.com/apply"
        assert properties["Cover Letter"]["rich_text"][0]["text"]["content"] == sample_cover_letter
        assert properties["Job UID"]["rich_text"][0]["text"]["content"] == "test_job_123"
    
    def test_build_job_properties_minimal(self, sample_cover_letter):
        """Test building properties with minimal job data."""
        from jobscout.integrations.notion_sync import _build_job_properties
        
        minimal_job = Job(
            uid="minimal_job",
            source="test",
            title="Developer",
            company="TestCo",
            url="https://example.com"
        )
        
        properties = _build_job_properties(minimal_job, sample_cover_letter)
        
        # Check required fields are present
        assert properties["Job Title"]["title"][0]["text"]["content"] == "Developer"
        assert properties["Company"]["rich_text"][0]["text"]["content"] == "TestCo"
        assert properties["Status"]["select"]["name"] == "Shortlisted"
        assert properties["URL"]["url"] == "https://example.com/"
        assert properties["Location"]["rich_text"][0]["text"]["content"] == "Remote"  # Default
        assert properties["Source"]["select"]["name"] == "Test"
        
        # Check optional fields are not present
        assert "Description" not in properties
        assert "Tags" not in properties
        assert "Fit Score" not in properties
        assert "Apply URL" not in properties
        assert "Posted Date" not in properties
    
    def test_build_job_properties_long_text_truncation(self):
        """Test truncation of long text fields."""
        from jobscout.integrations.notion_sync import _build_job_properties
        
        long_description = "A" * 3000  # Longer than 2000 char limit
        long_cover_letter = "B" * 3000
        
        job = Job(
            uid="long_job",
            source="test",
            title="Developer",
            company="TestCo",
            url="https://example.com",
            description=long_description
        )
        
        properties = _build_job_properties(job, long_cover_letter)
        
        # Check truncation
        assert len(properties["Description"]["rich_text"][0]["text"]["content"]) == 2000
        assert len(properties["Cover Letter"]["rich_text"][0]["text"]["content"]) == 2000


class TestUtilityFunctions:
    """Test utility functions."""
    
    @patch('jobscout.integrations.notion_sync.NotionClient')
    def test_test_notion_connection_success(self, mock_client_class):
        """Test successful connection test."""
        mock_client = Mock()
        mock_client.query_database.return_value = {"results": []}
        mock_client_class.return_value = mock_client
        
        result = test_notion_connection()
        
        assert result is True
        mock_client.query_database.assert_called_once()
    
    @patch('jobscout.integrations.notion_sync.NotionClient')
    def test_test_notion_connection_failure(self, mock_client_class):
        """Test failed connection test."""
        mock_client_class.side_effect = NotionSyncError("Connection failed")
        
        result = test_notion_connection()
        
        assert result is False
    
    @patch('jobscout.integrations.notion_sync.NotionClient')
    def test_get_notion_stats(self, mock_client_class):
        """Test getting Notion statistics."""
        mock_client = Mock()
        mock_client.query_database.return_value = {
            "results": [
                {
                    "properties": {
                        "Status": {"select": {"name": "Shortlisted"}},
                        "Source": {"select": {"name": "Remotive"}},
                        "Company": {"rich_text": [{"text": {"content": "TechCorp"}}]}
                    }
                },
                {
                    "properties": {
                        "Status": {"select": {"name": "Applied"}},
                        "Source": {"select": {"name": "RemoteOK"}},
                        "Company": {"rich_text": [{"text": {"content": "WebCorp"}}]}
                    }
                }
            ]
        }
        mock_client_class.return_value = mock_client
        
        stats = get_notion_stats()
        
        assert stats["total_jobs"] == 2
        assert stats["by_status"]["Shortlisted"] == 1
        assert stats["by_status"]["Applied"] == 1
        assert stats["by_source"]["Remotive"] == 1
        assert stats["by_source"]["RemoteOK"] == 1
        assert stats["by_company"]["TechCorp"] == 1
        assert stats["by_company"]["WebCorp"] == 1
    
    @patch('jobscout.integrations.notion_sync.NotionClient')
    def test_get_notion_stats_error(self, mock_client_class):
        """Test getting stats with error."""
        mock_client_class.side_effect = NotionSyncError("Query failed")
        
        stats = get_notion_stats()
        
        assert "error" in stats
        assert "Query failed" in stats["error"]


class TestIntegrationWithGraph:
    """Test integration with job search graph."""
    
    @patch('jobscout.integrations.notion_sync.push_to_notion')
    def test_graph_integration_success(self, mock_push):
        """Test successful integration with graph workflow."""
        mock_push.return_value = True
        
        # This would be called from the graph workflow
        from jobscout.integrations.notion_sync import push_to_notion
        from jobscout.models import Job
        
        job = Job(
            uid="integration_test",
            source="test",
            title="Test Job",
            company="TestCorp",
            url="https://example.com"
        )
        
        result = push_to_notion(job, "Test cover letter")
        
        assert result is True
        mock_push.assert_called_once_with(job, "Test cover letter")
    
    @patch('jobscout.integrations.notion_sync.push_to_notion')
    def test_graph_integration_failure_handling(self, mock_push):
        """Test error handling in graph integration."""
        mock_push.return_value = False
        
        from jobscout.integrations.notion_sync import push_to_notion
        from jobscout.models import Job
        
        job = Job(
            uid="integration_test",
            source="test",
            title="Test Job",
            company="TestCorp",
            url="https://example.com"
        )
        
        # Should not raise exception even if push fails
        result = push_to_notion(job, "Test cover letter")
        
        assert result is False
        mock_push.assert_called_once()


class TestEnvironmentConfiguration:
    """Test environment-based configuration."""
    
    @patch.dict(os.environ, {
        "NOTION_TOKEN": "env_token",
        "NOTION_DB_ID": "env_db_id"
    })
    def test_environment_configuration(self):
        """Test configuration from environment variables."""
        client = NotionClient()
        
        assert client.token == "env_token"
        assert client.database_id == "env_db_id"
    
    @patch.dict(os.environ, {}, clear=True)
    def test_missing_environment_configuration(self):
        """Test behavior with missing environment variables."""
        with pytest.raises(NotionSyncError, match="NOTION_TOKEN not configured"):
            NotionClient()