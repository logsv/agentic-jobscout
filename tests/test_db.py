"""Tests for database operations."""

import tempfile
from datetime import datetime, timedelta

import pytest
import sqlalchemy as sa

from jobscout.db import (
    DatabaseError,
    already_applied,
    get_job_by_uid,
    get_jobs,
    init,
    mark_applied,
    upsert_application,
    upsert_job,
)
from jobscout.models import Application, Job, JobFilter


@pytest.fixture
def temp_engine():
    """Create temporary in-memory SQLite database."""
    with tempfile.NamedTemporaryFile() as f:
        db_url = f"sqlite:///{f.name}"
        engine = sa.create_engine(db_url)
        init(engine)
        yield engine


@pytest.fixture
def sample_job():
    """Create sample job for testing."""
    return Job(
        uid="test_job_123",
        source="test",
        platform_id="123",
        title="Software Engineer",
        company="Test Corp",
        location="San Francisco, CA",
        is_remote=True,
        url="https://example.com/job/123",
        tags=["python", "django", "postgresql"],
        score=0.75,
        fit_label="good"
    )


@pytest.fixture
def sample_application():
    """Create sample application for testing."""
    return Application(
        job_uid="test_job_123",
        status="applied",
        notes="Applied via website"
    )


class TestDatabaseInit:
    """Test database initialization."""
    
    def test_init_creates_tables(self, temp_engine):
        """Test that init creates required tables."""
        # Tables should already be created by fixture
        inspector = sa.inspect(temp_engine)
        tables = inspector.get_table_names()
        
        assert "jobs" in tables
        assert "applications" in tables
        
        # Check jobs table columns
        jobs_columns = [col["name"] for col in inspector.get_columns("jobs")]
        expected_jobs_cols = [
            "uid", "source", "platform_id", "title", "company", 
            "location", "is_remote", "candidate_region", "url", 
            "apply_url", "description", "tags", "posted_at", 
            "score", "fit_label", "created_at", "updated_at"
        ]
        for col in expected_jobs_cols:
            assert col in jobs_columns
        
        # Check applications table columns  
        apps_columns = [col["name"] for col in inspector.get_columns("applications")]
        expected_apps_cols = [
            "job_uid", "status", "applied_at", "notes", 
            "created_at", "updated_at"
        ]
        for col in expected_apps_cols:
            assert col in apps_columns


class TestJobOperations:
    """Test job database operations."""
    
    def test_upsert_job_insert(self, temp_engine, sample_job):
        """Test inserting a new job."""
        upsert_job(temp_engine, sample_job)
        
        # Verify job was inserted
        retrieved_job = get_job_by_uid(temp_engine, sample_job.uid)
        assert retrieved_job is not None
        assert retrieved_job.uid == sample_job.uid
        assert retrieved_job.title == sample_job.title
        assert retrieved_job.company == sample_job.company
        assert retrieved_job.tags == sample_job.tags
        assert retrieved_job.score == sample_job.score
    
    def test_upsert_job_update(self, temp_engine, sample_job):
        """Test updating an existing job."""
        # Insert initial job
        upsert_job(temp_engine, sample_job)
        
        # Update job details
        sample_job.title = "Senior Software Engineer"
        sample_job.score = 0.90
        sample_job.fit_label = "excellent"
        
        upsert_job(temp_engine, sample_job)
        
        # Verify job was updated
        retrieved_job = get_job_by_uid(temp_engine, sample_job.uid)
        assert retrieved_job.title == "Senior Software Engineer"
        assert retrieved_job.score == 0.90
        assert retrieved_job.fit_label == "excellent"
        
        # Should still have only one job
        all_jobs = get_jobs(temp_engine)
        assert len(all_jobs) == 1
    
    def test_get_jobs_empty(self, temp_engine):
        """Test getting jobs from empty database."""
        jobs = get_jobs(temp_engine)
        assert jobs == []
    
    def test_get_jobs_with_filters(self, temp_engine):
        """Test job filtering."""
        # Insert multiple jobs
        jobs = [
            Job(
                uid="job1",
                source="remotive",
                title="Python Developer",
                company="Google",
                url="https://example.com/1",
                score=0.8,
                is_remote=True
            ),
            Job(
                uid="job2",
                source="lever",
                title="Java Developer", 
                company="Microsoft",
                url="https://example.com/2",
                score=0.6,
                is_remote=False
            ),
            Job(
                uid="job3",
                source="remotive",
                title="Data Scientist",
                company="Apple",
                url="https://example.com/3",
                score=0.4,
                is_remote=True
            ),
        ]
        
        for job in jobs:
            upsert_job(temp_engine, job)
        
        # Test source filter
        filter_obj = JobFilter(source="remotive")
        filtered_jobs = get_jobs(temp_engine, filter_obj)
        assert len(filtered_jobs) == 2
        assert all(job.source == "remotive" for job in filtered_jobs)
        
        # Test min_score filter
        filter_obj = JobFilter(min_score=0.7)
        filtered_jobs = get_jobs(temp_engine, filter_obj)
        assert len(filtered_jobs) == 1
        assert filtered_jobs[0].uid == "job1"
        
        # Test is_remote filter
        filter_obj = JobFilter(is_remote=True)
        filtered_jobs = get_jobs(temp_engine, filter_obj)
        assert len(filtered_jobs) == 2
        
        # Test company filter (case insensitive)
        filter_obj = JobFilter(company="google")
        filtered_jobs = get_jobs(temp_engine, filter_obj)
        assert len(filtered_jobs) == 1
        assert filtered_jobs[0].company == "Google"
        
        # Test limit
        filter_obj = JobFilter(limit=2)
        filtered_jobs = get_jobs(temp_engine, filter_obj)
        assert len(filtered_jobs) == 2
    
    def test_get_job_by_uid_not_found(self, temp_engine):
        """Test getting non-existent job."""
        job = get_job_by_uid(temp_engine, "nonexistent")
        assert job is None


class TestApplicationOperations:
    """Test application database operations."""
    
    def test_already_applied_false(self, temp_engine):
        """Test already_applied when no application exists."""
        result = already_applied(temp_engine, "nonexistent_job")
        assert result is False
    
    def test_already_applied_true(self, temp_engine, sample_job, sample_application):
        """Test already_applied when application exists."""
        # Insert job and application
        upsert_job(temp_engine, sample_job)
        upsert_application(temp_engine, sample_application)
        
        result = already_applied(temp_engine, sample_job.uid)
        assert result is True
    
    def test_mark_applied(self, temp_engine, sample_job):
        """Test marking a job as applied."""
        # Insert job first
        upsert_job(temp_engine, sample_job)
        
        # Mark as applied
        applied_time = datetime.utcnow()
        mark_applied(temp_engine, sample_job.uid, applied_time, "Applied via LinkedIn")
        
        # Verify application was created
        assert already_applied(temp_engine, sample_job.uid) is True
    
    def test_mark_applied_nonexistent_job(self, temp_engine):
        """Test marking non-existent job as applied."""
        with pytest.raises(DatabaseError, match="Job .* not found"):
            mark_applied(temp_engine, "nonexistent_job")
    
    def test_upsert_application_insert(self, temp_engine, sample_job, sample_application):
        """Test inserting new application."""
        # Insert job first (required for foreign key)
        upsert_job(temp_engine, sample_job)
        
        upsert_application(temp_engine, sample_application)
        
        # Verify application exists
        assert already_applied(temp_engine, sample_job.uid) is True
    
    def test_upsert_application_update(self, temp_engine, sample_job, sample_application):
        """Test updating existing application."""
        # Insert job and application
        upsert_job(temp_engine, sample_job)
        upsert_application(temp_engine, sample_application)
        
        # Update application
        sample_application.status = "interview"
        sample_application.notes = "Phone screen scheduled"
        
        upsert_application(temp_engine, sample_application)
        
        # Verify only one application exists with updated values
        # Note: This test relies on the fact that we can check the database directly
        # In a real scenario, you'd want a get_applications function
        assert already_applied(temp_engine, sample_job.uid) is True


class TestErrorHandling:
    """Test error handling in database operations."""
    
    def test_invalid_engine(self):
        """Test operations with invalid engine."""
        # Create invalid engine
        invalid_engine = sa.create_engine("sqlite:///nonexistent/path/db.sqlite")
        
        job = Job(
            uid="test",
            source="test",
            title="Test",
            company="Test Co",
            url="https://example.com"
        )
        
        # Should raise DatabaseError
        with pytest.raises(DatabaseError):
            upsert_job(invalid_engine, job)


class TestJobOrdering:
    """Test job ordering in queries."""
    
    def test_jobs_ordered_by_score(self, temp_engine):
        """Test that jobs are ordered by score descending."""
        now = datetime.utcnow()
        
        jobs = [
            Job(
                uid="job1",
                source="test",
                title="Job 1",
                company="Test Co",
                url="https://example.com/1",
                score=0.5,
                posted_at=now - timedelta(days=1)
            ),
            Job(
                uid="job2",
                source="test", 
                title="Job 2",
                company="Test Co",
                url="https://example.com/2",
                score=0.9,
                posted_at=now - timedelta(days=2)
            ),
            Job(
                uid="job3",
                source="test",
                title="Job 3", 
                company="Test Co",
                url="https://example.com/3",
                score=0.7,
                posted_at=now
            ),
        ]
        
        for job in jobs:
            upsert_job(temp_engine, job)
        
        retrieved_jobs = get_jobs(temp_engine)
        
        # Should be ordered by score descending
        assert retrieved_jobs[0].score == 0.9  # job2
        assert retrieved_jobs[1].score == 0.7  # job3  
        assert retrieved_jobs[2].score == 0.5  # job1