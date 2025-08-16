"""Tests for Gmail watcher integration."""

import base64
import json
import os
import tempfile
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import pytest
import sqlalchemy as sa

from jobscout.db import init, upsert_job
from jobscout.integrations.gmail_watcher import (
    GmailWatcher,
    GmailWatcherError,
    JobApplication,
    MessageLite,
    create_gmail_watcher,
    test_gmail_connection,
)
from jobscout.models import Job


# Sample MIME message payloads for testing
SAMPLE_GREENHOUSE_EMAIL = {
    "id": "msg_greenhouse_123",
    "threadId": "thread_123",
    "snippet": "Thank you for your application to the Senior Python Developer position at TechCorp.",
    "payload": {
        "headers": [
            {"name": "From", "value": "TechCorp Talent Team <noreply@boards.greenhouse.io>"},
            {"name": "Subject", "value": "Application received - Senior Python Developer at TechCorp"},
            {"name": "Date", "value": "Wed, 15 Nov 2023 10:30:00 -0800"}
        ],
        "mimeType": "multipart/alternative",
        "parts": [
            {
                "mimeType": "text/plain",
                "body": {
                    "data": base64.urlsafe_b64encode("""Thank you for your application to the Senior Python Developer position at TechCorp.

We have received your application and our team will review it carefully. You can expect to hear back from us within 5-7 business days.

If you have any questions, please don't hesitate to reach out.

Best regards,
TechCorp Talent Team

View your application: https://boards.greenhouse.io/techcorp/jobs/4567890123
""".encode()).decode()
                }
            },
            {
                "mimeType": "text/html", 
                "body": {
                    "data": base64.urlsafe_b64encode("""<html><body>
<h2>Thank you for your application!</h2>
<p>Thank you for your application to the <strong>Senior Python Developer</strong> position at <strong>TechCorp</strong>.</p>
<p>We have received your application and our team will review it carefully.</p>
<p><a href="https://boards.greenhouse.io/techcorp/jobs/4567890123">View your application</a></p>
</body></html>""".encode()).decode()
                }
            }
        ]
    }
}

SAMPLE_LEVER_EMAIL = {
    "id": "msg_lever_456",
    "threadId": "thread_456", 
    "snippet": "We received your application for the Full Stack Engineer role at WebCorp.",
    "payload": {
        "headers": [
            {"name": "From", "value": "WebCorp <no-reply@lever.co>"},
            {"name": "Subject", "value": "Application Confirmation - Full Stack Engineer"},
            {"name": "Date", "value": "Thu, 16 Nov 2023 14:15:00 -0800"}
        ],
        "mimeType": "text/plain",
        "body": {
            "data": base64.urlsafe_b64encode("""Hi there,

We received your application for the Full Stack Engineer role at WebCorp.

Thanks for your interest in joining our team! We'll be in touch soon with next steps.

You can view the job posting here: https://jobs.lever.co/webcorp/full-stack-engineer

Best,
WebCorp Recruiting Team
""".encode()).decode()
        }
    }
}

SAMPLE_COMPANY_EMAIL = {
    "id": "msg_company_789",
    "threadId": "thread_789",
    "snippet": "Thank you for applying to DataCorp. We have received your application for the Data Scientist position.",
    "payload": {
        "headers": [
            {"name": "From", "value": "DataCorp Recruiting <recruiting@datacorp.com>"},
            {"name": "Subject", "value": "Thank you for your application - Data Scientist"},
            {"name": "Date", "value": "Fri, 17 Nov 2023 09:45:00 -0800"}
        ],
        "mimeType": "text/plain",
        "body": {
            "data": base64.urlsafe_b64encode("""Dear Candidate,

Thank you for applying to DataCorp. We have received your application for the Data Scientist position.

Our team will review your application and contact you within 2 weeks if we would like to move forward.

We appreciate your interest in DataCorp!

Best regards,
DataCorp Recruiting Team
recruiting@datacorp.com
""".encode()).decode()
        }
    }
}

SAMPLE_GENERIC_EMAIL = {
    "id": "msg_generic_101",
    "threadId": "thread_101",
    "snippet": "Your application has been successfully submitted.",
    "payload": {
        "headers": [
            {"name": "From", "value": "noreply@jobboard.com"},
            {"name": "Subject", "value": "Application submitted successfully"},
            {"name": "Date", "value": "Sat, 18 Nov 2023 11:20:00 -0800"}
        ],
        "mimeType": "text/plain",
        "body": {
            "data": base64.urlsafe_b64encode("""Your application has been successfully submitted.

Thank you for your interest in our opportunities.

Best regards,
JobBoard Team
""".encode()).decode()
        }
    }
}


@pytest.fixture
def temp_credentials():
    """Create temporary credential files for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create mock client secret file
        client_secret = {
            "installed": {
                "client_id": "test_client_id",
                "client_secret": "test_client_secret",
                "redirect_uris": ["http://localhost"]
            }
        }
        
        client_secret_path = os.path.join(temp_dir, "client_secret.json")
        with open(client_secret_path, 'w') as f:
            json.dump(client_secret, f)
        
        token_path = os.path.join(temp_dir, "token.json")
        
        yield client_secret_path, token_path


@pytest.fixture
def temp_engine():
    """Create temporary database engine."""
    with tempfile.NamedTemporaryFile() as f:
        db_url = f"sqlite:///{f.name}"
        engine = sa.create_engine(db_url)
        init(engine)
        yield engine


@pytest.fixture
def sample_jobs(temp_engine):
    """Create sample jobs in database."""
    jobs = [
        Job(
            uid="job_techcorp_python",
            source="greenhouse",
            platform_id="4567890123",
            title="Senior Python Developer", 
            company="TechCorp",
            location="Remote",
            is_remote=True,
            url="https://boards.greenhouse.io/techcorp/jobs/4567890123",
            posted_at=datetime.utcnow() - timedelta(days=2)
        ),
        Job(
            uid="job_webcorp_fullstack",
            source="lever",
            platform_id="fullstack-engineer",
            title="Full Stack Engineer",
            company="WebCorp", 
            location="San Francisco",
            is_remote=False,
            url="https://jobs.lever.co/webcorp/full-stack-engineer",
            posted_at=datetime.utcnow() - timedelta(days=5)
        ),
        Job(
            uid="job_datacorp_scientist",
            source="company",
            platform_id="data-scientist-123",
            title="Data Scientist",
            company="DataCorp",
            location="Remote",
            is_remote=True,
            url="https://datacorp.com/careers/data-scientist",
            posted_at=datetime.utcnow() - timedelta(days=1)
        )
    ]
    
    for job in jobs:
        upsert_job(temp_engine, job)
    
    return jobs


@pytest.fixture
def mock_gmail_service():
    """Mock Gmail API service."""
    service = Mock()
    
    # Mock messages list
    service.users().messages().list().execute.return_value = {
        "messages": [
            {"id": "msg_greenhouse_123"},
            {"id": "msg_lever_456"},
            {"id": "msg_company_789"}
        ]
    }
    
    # Mock message get responses
    def mock_message_get(*args, **kwargs):
        message_id = kwargs.get('id')
        if message_id == "msg_greenhouse_123":
            return Mock(execute=lambda: SAMPLE_GREENHOUSE_EMAIL)
        elif message_id == "msg_lever_456":
            return Mock(execute=lambda: SAMPLE_LEVER_EMAIL)
        elif message_id == "msg_company_789":
            return Mock(execute=lambda: SAMPLE_COMPANY_EMAIL)
        else:
            return Mock(execute=lambda: SAMPLE_GENERIC_EMAIL)
    
    service.users().messages().get.side_effect = mock_message_get
    
    # Mock labels
    service.users().labels().list().execute.return_value = {
        "labels": [{"id": "label_123", "name": "JobScout/Applied"}]
    }
    
    service.users().labels().create().execute.return_value = {
        "id": "new_label_456", "name": "JobScout/Applied"
    }
    
    # Mock thread modify
    service.users().threads().modify().execute.return_value = {}
    
    return service


class TestGmailWatcherInit:
    """Test GmailWatcher initialization."""
    
    @patch('jobscout.integrations.gmail_watcher.GMAIL_AVAILABLE', False)
    def test_gmail_not_available(self):
        """Test initialization when Gmail packages not available."""
        with pytest.raises(GmailWatcherError, match="Google API packages not installed"):
            GmailWatcher()
    
    def test_missing_client_secret_path(self):
        """Test initialization without client secret path."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(GmailWatcherError, match="GOOGLE_CLIENT_SECRET_PATH not configured"):
                GmailWatcher()
    
    @patch('jobscout.integrations.gmail_watcher.build')
    @patch('jobscout.integrations.gmail_watcher.Credentials.from_authorized_user_file')
    def test_init_with_existing_token(self, mock_creds_from_file, mock_build, temp_credentials):
        """Test initialization with existing valid token."""
        client_secret_path, token_path = temp_credentials
        
        # Mock existing valid credentials
        mock_creds = Mock()
        mock_creds.valid = True
        mock_creds_from_file.return_value = mock_creds
        
        # Create existing token file
        with open(token_path, 'w') as f:
            f.write('{"token": "test_token"}')
        
        watcher = GmailWatcher(
            client_secret_path=client_secret_path,
            token_path=token_path
        )
        
        assert watcher.client_secret_path == client_secret_path
        assert watcher.token_path == token_path
        mock_build.assert_called_once_with('gmail', 'v1', credentials=mock_creds)


class TestMessageExtraction:
    """Test message parsing and extraction."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_extract_body_text_only(self, mock_build):
        """Test extracting plain text body."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.service = Mock()
        
        payload = {
            "mimeType": "text/plain",
            "body": {
                "data": base64.urlsafe_b64encode("Plain text content".encode()).decode()
            }
        }
        
        text_body, html_body = watcher._extract_body(payload)
        
        assert text_body == "Plain text content"
        assert html_body is None
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_extract_body_multipart(self, mock_build):
        """Test extracting from multipart message."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.service = Mock()
        
        payload = {
            "mimeType": "multipart/alternative",
            "parts": [
                {
                    "mimeType": "text/plain",
                    "body": {
                        "data": base64.urlsafe_b64encode("Plain text".encode()).decode()
                    }
                },
                {
                    "mimeType": "text/html",
                    "body": {
                        "data": base64.urlsafe_b64encode("<p>HTML content</p>".encode()).decode()
                    }
                }
            ]
        }
        
        text_body, html_body = watcher._extract_body(payload)
        
        assert text_body == "Plain text"
        assert html_body == "<p>HTML content</p>"


class TestEmailParsing:
    """Test email parsing for job applications."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_parse_greenhouse_email(self, mock_build):
        """Test parsing Greenhouse application email."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.service = Mock()
        
        message = MessageLite(
            id="msg_123",
            thread_id="thread_123",
            subject="Application received - Senior Python Developer at TechCorp",
            sender="TechCorp Talent Team <noreply@boards.greenhouse.io>",
            date=datetime.now(),
            snippet="Thank you for your application to the Senior Python Developer position.",
            body_text="Thank you for your application to the Senior Python Developer position at TechCorp."
        )
        
        application = watcher.parse_message(message)
        
        assert application is not None
        assert application.company == "TechCorp"
        assert application.title == "Senior Python Developer"
        assert application.source_guess == "greenhouse"
        assert application.confidence > 0.8
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_parse_lever_email(self, mock_build):
        """Test parsing Lever application email."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.service = Mock()
        
        message = MessageLite(
            id="msg_456",
            thread_id="thread_456", 
            subject="Application Confirmation - Full Stack Engineer",
            sender="WebCorp <no-reply@lever.co>",
            date=datetime.now(),
            snippet="We received your application for the Full Stack Engineer role.",
            body_text="We received your application for the Full Stack Engineer role at WebCorp."
        )
        
        application = watcher.parse_message(message)
        
        assert application is not None
        assert application.company == "WebCorp"
        assert application.title == "Full Stack Engineer"
        assert application.source_guess == "lever"
        assert application.confidence > 0.8
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_parse_company_email(self, mock_build):
        """Test parsing direct company application email."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.service = Mock()
        
        message = MessageLite(
            id="msg_789",
            thread_id="thread_789",
            subject="Thank you for your application - Data Scientist",
            sender="DataCorp Recruiting <recruiting@datacorp.com>",
            date=datetime.now(),
            snippet="Thank you for applying to DataCorp.",
            body_text="Thank you for applying to DataCorp. We have received your application for the Data Scientist position."
        )
        
        application = watcher.parse_message(message)
        
        assert application is not None
        assert application.company == "DataCorp"
        assert application.title == "Data Scientist"
        assert application.source_guess == "unknown"  # Not a known job board
        assert application.confidence > 0.6


class TestCompanyExtraction:
    """Test company name extraction."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_extract_company_from_domain(self, mock_build):
        """Test extracting company from email domain."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        company = watcher._extract_company("hiring@techcorp.com", "")
        assert company == "Techcorp"
        
        company = watcher._extract_company("noreply@webcorp.io", "")
        assert company == "Webcorp"
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_extract_company_from_sender_name(self, mock_build):
        """Test extracting company from sender name.""" 
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        company = watcher._extract_company("TechCorp Talent Team <noreply@boards.greenhouse.io>", "")
        assert company == "Techcorp"
        
        company = watcher._extract_company("WebCorp Recruiting <jobs@lever.co>", "")
        assert company == "Webcorp"
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_extract_company_from_body(self, mock_build):
        """Test extracting company from email body."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        body = "Thank you for your application to the position at DataCorp. We are excited to review your profile."
        company = watcher._extract_company("noreply@jobboard.com", body)
        assert company == "DataCorp"
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_extract_company_skip_generic_domains(self, mock_build):
        """Test skipping generic email domains."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        # Should skip gmail, outlook, etc.
        company = watcher._extract_company("user@gmail.com", "")
        assert company is None
        
        company = watcher._extract_company("test@outlook.com", "")
        assert company is None


class TestJobTitleExtraction:
    """Test job title extraction."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_extract_title_from_subject(self, mock_build):
        """Test extracting job title from subject line."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        title = watcher._extract_job_title(
            "Application received - Senior Python Developer at TechCorp",
            ""
        )
        assert title == "Senior Python Developer"
        
        title = watcher._extract_job_title(
            "Thank you for applying for the Data Scientist position",
            ""
        )
        assert title == "Data Scientist"
    
    @patch('jobscout.integrations.gmail_watcher.build')  
    def test_extract_title_from_body(self, mock_build):
        """Test extracting job title from body text."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        title = watcher._extract_job_title(
            "Application Confirmation",
            "Thank you for applying for the Full Stack Engineer position at our company."
        )
        assert title == "Full Stack Engineer"


class TestJobMatching:
    """Test job matching against database."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_resolve_job_uid_exact_match(self, mock_build, temp_engine, sample_jobs):
        """Test resolving job UID with exact match."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.engine = temp_engine
        
        application = JobApplication(
            company="TechCorp",
            title="Senior Python Developer",
            applied_at=datetime.now(),
            source_guess="greenhouse",
            thread_id="thread_123",
            message_id="msg_123"
        )
        
        job_uid = watcher.resolve_job_uid(application)
        assert job_uid == "job_techcorp_python"
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_resolve_job_uid_fuzzy_match(self, mock_build, temp_engine, sample_jobs):
        """Test resolving job UID with fuzzy matching."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.engine = temp_engine
        
        # Slightly different company/title names
        application = JobApplication(
            company="Tech Corp",  # Space instead of no space
            title="Sr Python Developer",  # Abbreviated
            applied_at=datetime.now(),
            source_guess="greenhouse", 
            thread_id="thread_123",
            message_id="msg_123"
        )
        
        job_uid = watcher.resolve_job_uid(application)
        assert job_uid == "job_techcorp_python"
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_resolve_job_uid_no_match(self, mock_build, temp_engine, sample_jobs):
        """Test resolving job UID with no match."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.engine = temp_engine
        
        # Completely different company
        application = JobApplication(
            company="DifferentCorp",
            title="Backend Engineer",
            applied_at=datetime.now(),
            source_guess="unknown",
            thread_id="thread_123", 
            message_id="msg_123"
        )
        
        job_uid = watcher.resolve_job_uid(application)
        assert job_uid is None
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_calculate_job_similarity(self, mock_build):
        """Test job similarity calculation."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        application = JobApplication(
            company="TechCorp",
            title="Senior Python Developer",
            applied_at=datetime.now(),
            source_guess="greenhouse",
            thread_id="thread_123",
            message_id="msg_123"
        )
        
        job = Job(
            uid="test_job",
            source="greenhouse",
            title="Senior Python Developer",
            company="TechCorp",
            url="https://example.com",
            posted_at=datetime.now() - timedelta(days=1)
        )
        
        similarity = watcher._calculate_job_similarity(application, job)
        assert similarity > 0.9  # Should be very high similarity


class TestGmailOperations:
    """Test Gmail API operations."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_search_inbox(self, mock_build, mock_gmail_service):
        """Test searching Gmail inbox."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.service = mock_gmail_service
        
        messages = watcher.search_inbox("application received", newer_than_days=7)
        
        assert len(messages) == 3
        assert all(isinstance(msg, MessageLite) for msg in messages)
        assert messages[0].id == "msg_greenhouse_123"
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_add_gmail_label(self, mock_build, mock_gmail_service):
        """Test adding Gmail label."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.service = mock_gmail_service
        
        success = watcher.add_gmail_label("thread_123", "JobScout/Applied")
        
        assert success is True
        mock_gmail_service.users().threads().modify.assert_called_once()
    
    @patch('jobscout.integrations.gmail_watcher.build') 
    def test_mark_job_applied(self, mock_build, temp_engine, sample_jobs):
        """Test marking job as applied."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.engine = temp_engine
        
        success = watcher.mark_job_applied(
            job_uid="job_techcorp_python",
            applied_at=datetime.now(),
            thread_id="thread_123",
            notes="Test application"
        )
        
        assert success is True


class TestProcessApplications:
    """Test end-to-end application processing."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_process_applications_success(self, mock_build, mock_gmail_service, temp_engine, sample_jobs):
        """Test successful application processing."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.service = mock_gmail_service
        watcher.engine = temp_engine
        
        applications = watcher.process_applications(auto_mark=True)
        
        assert len(applications) >= 2  # Should process at least Greenhouse and Lever emails
        assert all(isinstance(app, JobApplication) for app in applications)
        
        # Check that high-confidence applications were processed
        high_conf_apps = [app for app in applications if app.confidence > 0.7]
        assert len(high_conf_apps) >= 2
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_process_applications_no_auto_mark(self, mock_build, mock_gmail_service, temp_engine, sample_jobs):
        """Test processing without auto-marking."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__ 
        watcher.service = mock_gmail_service
        watcher.engine = temp_engine
        
        applications = watcher.process_applications(auto_mark=False)
        
        assert len(applications) >= 2
        # Should not attempt to mark jobs as applied
        mock_gmail_service.users().threads().modify.assert_not_called()


class TestConfidenceScoring:
    """Test confidence scoring for applications."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_high_confidence_greenhouse(self, mock_build):
        """Test high confidence for Greenhouse emails."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        message = MessageLite(
            id="msg_123",
            thread_id="thread_123",
            subject="Application received - Senior Developer at TechCorp",
            sender="noreply@boards.greenhouse.io",
            date=datetime.now(),
            snippet="Thank you for your application",
            body_text="Application received for Senior Developer position"
        )
        
        confidence = watcher._calculate_confidence(
            message, "TechCorp", "Senior Developer", "greenhouse"
        )
        
        assert confidence >= 0.9
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_medium_confidence_unknown_source(self, mock_build):
        """Test medium confidence for unknown sources."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        message = MessageLite(
            id="msg_123",
            thread_id="thread_123", 
            subject="Thank you for applying",
            sender="recruiting@company.com",
            date=datetime.now(),
            snippet="We received your application",
            body_text="We received your application"
        )
        
        confidence = watcher._calculate_confidence(
            message, "Company", None, "unknown"
        )
        
        assert 0.4 <= confidence <= 0.7
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_low_confidence_missing_info(self, mock_build):
        """Test low confidence with missing information."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        message = MessageLite(
            id="msg_123",
            thread_id="thread_123",
            subject="Email notification",
            sender="noreply@system.com", 
            date=datetime.now(),
            snippet="System notification",
            body_text="System notification"
        )
        
        confidence = watcher._calculate_confidence(
            message, None, None, "unknown"
        )
        
        assert confidence <= 0.3


class TestErrorHandling:
    """Test error handling and edge cases."""
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_gmail_api_error(self, mock_build):
        """Test handling Gmail API errors."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        mock_service = Mock()
        mock_service.users().messages().list().execute.side_effect = Exception("API Error")
        watcher.service = mock_service
        
        with pytest.raises(GmailWatcherError, match="Search failed"):
            watcher.search_inbox("test query")
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_malformed_email_handling(self, mock_build):
        """Test handling malformed email data."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        
        # Missing required fields
        malformed_message = MessageLite(
            id="msg_123",
            thread_id="thread_123",
            subject="",  # Empty subject
            sender="",   # Empty sender
            date=datetime.now(),
            snippet=""
        )
        
        application = watcher.parse_message(malformed_message)
        # Should return None for unparseable messages
        assert application is None
    
    @patch('jobscout.integrations.gmail_watcher.build')
    def test_database_error_handling(self, mock_build):
        """Test handling database errors."""
        watcher = GmailWatcher.__new__(GmailWatcher)  # Skip __init__
        watcher.engine = None  # No database engine
        
        application = JobApplication(
            company="TestCorp",
            title="Developer",
            applied_at=datetime.now(),
            source_guess="unknown",
            thread_id="thread_123",
            message_id="msg_123"
        )
        
        # Should handle gracefully
        job_uid = watcher.resolve_job_uid(application)
        assert job_uid is None


class TestUtilityFunctions:
    """Test utility functions."""
    
    @patch('jobscout.integrations.gmail_watcher.GmailWatcher')
    def test_create_gmail_watcher(self, mock_watcher_class):
        """Test Gmail watcher factory function."""
        mock_engine = Mock()
        
        watcher = create_gmail_watcher(mock_engine)
        
        mock_watcher_class.assert_called_once_with(engine=mock_engine)
    
    @patch('jobscout.integrations.gmail_watcher.create_gmail_watcher')
    def test_test_gmail_connection_success(self, mock_create_watcher):
        """Test successful Gmail connection test."""
        mock_watcher = Mock()
        mock_watcher.search_inbox.return_value = []
        mock_create_watcher.return_value = mock_watcher
        
        result = test_gmail_connection()
        
        assert result is True
        mock_watcher.search_inbox.assert_called_once()
    
    @patch('jobscout.integrations.gmail_watcher.create_gmail_watcher')
    def test_test_gmail_connection_failure(self, mock_create_watcher):
        """Test failed Gmail connection test."""
        mock_create_watcher.side_effect = GmailWatcherError("Connection failed")
        
        result = test_gmail_connection()
        
        assert result is False


class TestEnvironmentConfiguration:
    """Test environment-based configuration."""
    
    @patch.dict(os.environ, {
        "GOOGLE_CLIENT_SECRET_PATH": "/path/to/secret.json",
        "GOOGLE_TOKEN_PATH": "/path/to/token.json"
    })
    @patch('jobscout.integrations.gmail_watcher.build')
    @patch('os.path.exists')
    def test_environment_configuration(self, mock_exists, mock_build):
        """Test configuration from environment variables."""
        mock_exists.return_value = True
        
        with patch('jobscout.integrations.gmail_watcher.InstalledAppFlow') as mock_flow:
            mock_creds = Mock()
            mock_creds.valid = True
            mock_flow.from_client_secrets_file().run_local_server.return_value = mock_creds
            
            watcher = GmailWatcher()
            
            assert watcher.client_secret_path == "/path/to/secret.json"
            assert watcher.token_path == "/path/to/token.json"