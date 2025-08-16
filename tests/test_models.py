"""Tests for pydantic models."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from jobscout.models import Application, Job, JobFilter, ScoringConfig, score_to_fit_label


class TestJob:
    """Test Job model."""
    
    def test_job_creation_minimal(self):
        """Test job creation with minimal required fields."""
        job = Job(
            uid="test_123",
            source="test",
            title="Software Engineer",
            company="Test Corp",
            url="https://example.com/job"
        )
        
        assert job.uid == "test_123"
        assert job.source == "test"
        assert job.title == "Software Engineer"
        assert job.company == "Test Corp"
        assert str(job.url) == "https://example.com/job"
        assert job.is_remote is False
        assert job.tags == []
        assert job.score is None
    
    def test_job_creation_full(self):
        """Test job creation with all fields."""
        posted_at = datetime(2024, 1, 1, 12, 0, 0)
        
        job = Job(
            uid="test_456",
            source="remotive",
            platform_id="456",
            title="Senior Python Developer",
            company="Remote Corp",
            location="San Francisco, CA",
            is_remote=True,
            candidate_region="US",
            url="https://example.com/job/456",
            apply_url="https://example.com/apply/456",
            description="Great job opportunity",
            tags=["python", "django", "postgresql"],
            posted_at=posted_at,
            score=0.85,
            fit_label="excellent"
        )
        
        assert job.platform_id == "456"
        assert job.is_remote is True
        assert job.candidate_region == "US"
        assert job.apply_url is not None
        assert job.description == "Great job opportunity"
        assert job.tags == ["python", "django", "postgresql"]
        assert job.posted_at == posted_at
        assert job.score == 0.85
        assert job.fit_label == "excellent"
    
    def test_job_create_uid(self):
        """Test UID generation helper."""
        uid = Job.create_uid("remotive", "12345")
        assert uid == "remotive_12345"
    
    def test_job_update_score(self):
        """Test score update with clamping."""
        job = Job(
            uid="test_789",
            source="test",
            title="Engineer",
            company="Test Co",
            url="https://example.com/job"
        )
        
        # Test normal score
        job.update_score(0.75, "good")
        assert job.score == 0.75
        assert job.fit_label == "good"
        
        # Test score clamping
        job.update_score(1.5, "excellent")  # Should clamp to 1.0
        assert job.score == 1.0
        
        job.update_score(-0.5, "poor")  # Should clamp to 0.0
        assert job.score == 0.0
    
    def test_job_validation_errors(self):
        """Test validation errors for invalid data."""
        # Missing required fields
        with pytest.raises(ValidationError):
            Job()
        
        # Invalid URL
        with pytest.raises(ValidationError):
            Job(
                uid="test",
                source="test",
                title="Engineer",
                company="Test Co",
                url="not-a-url"
            )
        
        # Invalid score range
        with pytest.raises(ValidationError):
            Job(
                uid="test",
                source="test",
                title="Engineer",
                company="Test Co",
                url="https://example.com",
                score=1.5  # > 1.0
            )


class TestApplication:
    """Test Application model."""
    
    def test_application_creation(self):
        """Test application creation."""
        app = Application(job_uid="test_123")
        
        assert app.job_uid == "test_123"
        assert app.status == "applied"  # Default
        assert app.notes == ""  # Default
        assert isinstance(app.applied_at, datetime)
    
    def test_application_with_details(self):
        """Test application with all details."""
        applied_at = datetime(2024, 1, 15, 10, 30, 0)
        
        app = Application(
            job_uid="test_456",
            status="interview",
            applied_at=applied_at,
            notes="Phone screening completed"
        )
        
        assert app.status == "interview"
        assert app.applied_at == applied_at
        assert app.notes == "Phone screening completed"


class TestJobFilter:
    """Test JobFilter model."""
    
    def test_empty_filter(self):
        """Test filter with defaults."""
        filter_obj = JobFilter()
        
        assert filter_obj.source is None
        assert filter_obj.min_score is None
        assert filter_obj.limit == 100
    
    def test_filter_with_criteria(self):
        """Test filter with all criteria."""
        posted_after = datetime(2024, 1, 1)
        
        filter_obj = JobFilter(
            source="remotive",
            min_score=0.5,
            max_score=0.9,
            is_remote=True,
            company="google",
            location="remote",
            tags=["python", "django"],
            posted_after=posted_after,
            limit=50
        )
        
        assert filter_obj.source == "remotive"
        assert filter_obj.min_score == 0.5
        assert filter_obj.max_score == 0.9
        assert filter_obj.is_remote is True
        assert filter_obj.company == "google"
        assert filter_obj.location == "remote"
        assert filter_obj.tags == ["python", "django"]
        assert filter_obj.posted_after == posted_after
        assert filter_obj.limit == 50
    
    def test_filter_validation(self):
        """Test filter validation."""
        # Invalid score range
        with pytest.raises(ValidationError):
            JobFilter(min_score=1.5)
        
        # Invalid limit
        with pytest.raises(ValidationError):
            JobFilter(limit=0)
        
        with pytest.raises(ValidationError):
            JobFilter(limit=2000)


class TestScoringConfig:
    """Test ScoringConfig model."""
    
    def test_scoring_config_defaults(self):
        """Test default configuration."""
        config = ScoringConfig()
        
        assert config.target_skills == []
        assert config.skills_weight == 0.4
        assert config.experience_weight == 0.3
        assert config.location_weight == 0.2
        assert config.company_weight == 0.1
    
    def test_scoring_config_custom(self):
        """Test custom configuration."""
        config = ScoringConfig(
            target_skills=["python", "django"],
            target_experience=["senior", "lead"],
            preferred_locations=["remote"],
            preferred_companies=["google"],
            skills_weight=0.5,
            experience_weight=0.3,
            location_weight=0.1,
            company_weight=0.1
        )
        
        assert config.target_skills == ["python", "django"]
        assert config.skills_weight == 0.5
    
    def test_validate_weights(self):
        """Test weight validation."""
        config = ScoringConfig(
            skills_weight=0.4,
            experience_weight=0.3,
            location_weight=0.2,
            company_weight=0.1
        )
        
        # Should not raise
        config.validate_weights()
        
        # Invalid weights (don't sum to 1.0)
        config.skills_weight = 0.5
        with pytest.raises(ValueError, match="Weights must sum to 1.0"):
            config.validate_weights()


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_score_to_fit_label(self):
        """Test score to fit label conversion."""
        assert score_to_fit_label(0.1) == "poor"
        assert score_to_fit_label(0.4) == "fair"
        assert score_to_fit_label(0.6) == "good"
        assert score_to_fit_label(0.9) == "excellent"
        
        # Edge cases
        assert score_to_fit_label(0.0) == "poor"
        assert score_to_fit_label(0.3) == "fair"  # Boundary
        assert score_to_fit_label(0.5) == "good"  # Boundary
        assert score_to_fit_label(0.8) == "excellent"  # Boundary
        assert score_to_fit_label(1.0) == "excellent"