"""Tests for job filtering functions."""

import pytest

from jobscout.filters import (
    apply_custom_filters,
    filter_by_company_size,
    filter_by_experience_level,
    filter_by_salary_range,
    filter_by_technologies,
    has_keyword_exclusions,
    india_remote_ok,
)
from jobscout.models import Job


@pytest.fixture
def sample_jobs():
    """Create sample jobs for testing."""
    return [
        Job(
            uid="job1",
            source="test",
            title="Senior Python Developer",
            company="TechCorp",
            location="Remote",
            is_remote=True,
            url="https://example.com/job1",
            description="We are looking for a senior Python developer with Django experience",
            tags=["python", "django", "senior"]
        ),
        Job(
            uid="job2", 
            source="test",
            title="Junior JavaScript Developer", 
            company="Startup Inc",
            location="San Francisco, CA",
            is_remote=False,
            url="https://example.com/job2",
            description="Junior position for JavaScript and React development",
            tags=["javascript", "react", "junior"]
        ),
        Job(
            uid="job3",
            source="test", 
            title="Full Stack Engineer",
            company="BigTech Corp",
            location="Bangalore, India",
            is_remote=False,
            candidate_region="India",
            url="https://example.com/job3",
            description="Full stack role with Python and React. Salary $120k USD",
            tags=["python", "react", "fullstack"]
        ),
        Job(
            uid="job4",
            source="test",
            title="DevOps Engineer", 
            company="Cloud Solutions",
            location="US Only",
            is_remote=True,
            candidate_region="United States",
            url="https://example.com/job4",
            description="US citizens only. Must be eligible to work without sponsorship",
            tags=["devops", "aws", "kubernetes"]
        ),
        Job(
            uid="job5",
            source="test",
            title="Lead Software Engineer",
            company="Scale-up Co",
            location="Worldwide",
            is_remote=True,
            url="https://example.com/job5",
            description="Leading a team of engineers in a Series B company",
            tags=["leadership", "python", "scaling"]
        )
    ]


class TestIndiaRemoteOk:
    """Test India remote filtering function."""
    
    def test_remote_job_accepted(self):
        """Test that remote jobs are accepted."""
        job = Job(
            uid="remote1",
            source="test",
            title="Developer",
            company="RemoteCo",
            location="Anywhere",
            is_remote=True,
            url="https://example.com/remote1"
        )
        
        assert india_remote_ok(job) is True
    
    def test_india_location_accepted(self):
        """Test that India-based jobs are accepted."""
        job = Job(
            uid="india1",
            source="test", 
            title="Developer",
            company="Indian Co",
            location="Bangalore, India",
            is_remote=False,
            url="https://example.com/india1"
        )
        
        assert india_remote_ok(job) is True
    
    def test_global_location_accepted(self):
        """Test that global/worldwide jobs are accepted."""
        job = Job(
            uid="global1",
            source="test",
            title="Developer", 
            company="GlobalCo",
            location="Worldwide",
            is_remote=False,
            url="https://example.com/global1"
        )
        
        assert india_remote_ok(job) is True
    
    def test_us_only_rejected(self):
        """Test that US-only jobs are rejected."""
        job = Job(
            uid="us1",
            source="test",
            title="Developer",
            company="USCorp", 
            location="US Only",
            is_remote=True,
            url="https://example.com/us1"
        )
        
        assert india_remote_ok(job) is False
    
    def test_visa_sponsorship_rejected(self):
        """Test that jobs requiring visa sponsorship are rejected."""
        job = Job(
            uid="visa1",
            source="test",
            title="Developer",
            company="Corp",
            location="Remote",
            is_remote=True,
            url="https://example.com/visa1",
            description="Must be eligible to work in the US without visa sponsorship"
        )
        
        assert india_remote_ok(job) is False
    
    def test_asia_region_accepted(self):
        """Test that Asia/APAC region jobs are accepted."""
        job = Job(
            uid="asia1",
            source="test",
            title="Developer",
            company="AsiaCorp",
            location="Singapore",
            is_remote=False,
            candidate_region="Asia Pacific",
            url="https://example.com/asia1"
        )
        
        assert india_remote_ok(job) is True
    
    def test_europe_only_rejected(self):
        """Test that Europe-only jobs are rejected."""
        job = Job(
            uid="eu1",
            source="test",
            title="Developer",
            company="EuCorp",
            location="Berlin",
            is_remote=True,
            candidate_region="European Union",
            url="https://example.com/eu1"
        )
        
        assert india_remote_ok(job) is False
    
    def test_timezone_flexible_accepted(self):
        """Test that timezone-flexible jobs are accepted."""
        job = Job(
            uid="tz1",
            source="test",
            title="Developer with flexible timezone",
            company="FlexCorp",
            location="New York", 
            is_remote=False,
            url="https://example.com/tz1",
            description="We support async communication and flexible timezones"
        )
        
        assert india_remote_ok(job) is True


class TestExperienceLevelFilter:
    """Test experience level filtering."""
    
    def test_filter_senior_roles(self, sample_jobs):
        """Test filtering for senior roles."""
        filtered = filter_by_experience_level(sample_jobs, ["senior", "lead"])
        
        titles = [job.title for job in filtered]
        assert "Senior Python Developer" in titles
        assert "Lead Software Engineer" in titles
        assert "Junior JavaScript Developer" not in titles
    
    def test_empty_levels_returns_all(self, sample_jobs):
        """Test that empty levels list returns all jobs."""
        filtered = filter_by_experience_level(sample_jobs, [])
        assert len(filtered) == len(sample_jobs)
    
    def test_case_insensitive_matching(self, sample_jobs):
        """Test case insensitive experience level matching."""
        filtered = filter_by_experience_level(sample_jobs, ["SENIOR"])
        assert len(filtered) >= 1
        assert any("Senior" in job.title for job in filtered)


class TestTechnologyFilter:
    """Test technology filtering."""
    
    def test_filter_python_jobs(self, sample_jobs):
        """Test filtering for Python jobs."""
        filtered = filter_by_technologies(sample_jobs, ["python"])
        
        # Should include jobs with Python in title, description, or tags
        python_jobs = [job for job in filtered if "python" in job.title.lower() or 
                      "python" in (job.description or "").lower() or 
                      "python" in job.tags]
        assert len(python_jobs) >= 2
    
    def test_filter_multiple_technologies(self, sample_jobs):
        """Test filtering for multiple technologies."""
        filtered = filter_by_technologies(sample_jobs, ["python", "react"])
        
        # Should include jobs that mention either Python OR React
        assert len(filtered) >= 2
    
    def test_tags_included_in_search(self, sample_jobs):
        """Test that job tags are included in technology search."""
        filtered = filter_by_technologies(sample_jobs, ["django"])
        
        # Should find the job with django in tags
        assert len(filtered) >= 1
        assert any("django" in job.tags for job in filtered)


class TestCompanySizeFilter:
    """Test company size filtering."""
    
    def test_filter_startup(self, sample_jobs):
        """Test filtering for startup companies."""
        filtered = filter_by_company_size(sample_jobs, ["startup"])
        
        # Should include "Startup Inc"
        company_names = [job.company for job in filtered]
        assert any("Startup" in name for name in company_names)
    
    def test_filter_scale_up(self, sample_jobs):
        """Test filtering for scale-up companies."""
        filtered = filter_by_company_size(sample_jobs, ["scale-up"])
        
        # Should include job with "Series B" in description
        assert len(filtered) >= 1
        series_b_jobs = [job for job in filtered if "series b" in (job.description or "").lower()]
        assert len(series_b_jobs) >= 1
    
    def test_filter_big_tech(self, sample_jobs):
        """Test filtering for big tech companies."""
        filtered = filter_by_company_size(sample_jobs, ["big-tech"])
        
        # Should include "BigTech Corp"
        company_names = [job.company for job in filtered]
        assert any("BigTech" in name for name in company_names)


class TestSalaryFilter:
    """Test salary filtering."""
    
    def test_filter_salary_range(self, sample_jobs):
        """Test filtering by salary range."""
        filtered = filter_by_salary_range(sample_jobs, 100000, 150000)
        
        # Should include the job with $120k salary
        assert len(filtered) >= 1
        salary_job = next((job for job in filtered if "$120k" in (job.description or "")), None)
        assert salary_job is not None
    
    def test_include_jobs_without_salary(self, sample_jobs):
        """Test that jobs without salary mentions are included."""
        filtered = filter_by_salary_range(sample_jobs, 100000, 150000)
        
        # Should include jobs without salary information
        no_salary_jobs = [job for job in filtered if not job.description or 
                         "$" not in job.description]
        assert len(no_salary_jobs) >= 1


class TestKeywordExclusions:
    """Test keyword exclusion filtering."""
    
    def test_exclude_keywords(self, sample_jobs):
        """Test excluding jobs with specific keywords."""
        excluded = has_keyword_exclusions(sample_jobs[3], ["citizens only", "sponsorship"])
        assert excluded is True
        
        not_excluded = has_keyword_exclusions(sample_jobs[0], ["citizens only", "sponsorship"])
        assert not_excluded is False
    
    def test_case_insensitive_exclusions(self, sample_jobs):
        """Test case insensitive exclusion matching."""
        excluded = has_keyword_exclusions(sample_jobs[3], ["CITIZENS"])
        assert excluded is True


class TestCustomFilters:
    """Test combined custom filtering."""
    
    def test_india_only_filter(self, sample_jobs):
        """Test India-only filtering."""
        filtered = apply_custom_filters(sample_jobs, india_only=True)
        
        # Should exclude US-only job
        us_only_job = next((job for job in sample_jobs if "US Only" in job.location), None)
        assert us_only_job not in filtered
        
        # Should include remote and India-based jobs
        assert len(filtered) >= 3
    
    def test_combined_filters(self, sample_jobs):
        """Test multiple filters applied together."""
        filtered = apply_custom_filters(
            sample_jobs,
            experience_levels=["senior", "lead"],
            technologies=["python"],
            india_only=True,
            exclusions=["citizens only"]
        )
        
        # Should include senior Python jobs that are India-friendly
        # Should exclude US-only jobs
        assert len(filtered) >= 1
        
        for job in filtered:
            # Check that all filters are satisfied
            assert any(level in job.title.lower() or level in (job.description or "").lower() 
                      for level in ["senior", "lead"])
            assert india_remote_ok(job)
            assert not has_keyword_exclusions(job, ["citizens only"])
    
    def test_no_filters_returns_all(self, sample_jobs):
        """Test that no filters returns all jobs."""
        filtered = apply_custom_filters(
            sample_jobs,
            experience_levels=None,
            technologies=None,
            company_sizes=None,
            exclusions=None,
            india_only=False
        )
        assert len(filtered) == len(sample_jobs)
    
    def test_salary_range_filter(self, sample_jobs):
        """Test salary range in combined filters."""
        filtered = apply_custom_filters(
            sample_jobs,
            min_salary=100000,
            max_salary=150000,
            india_only=True
        )
        
        # Should include jobs with salary in range and jobs without salary info
        assert len(filtered) >= 1


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_empty_job_list(self):
        """Test filtering empty job list."""
        empty_list = []
        
        result = apply_custom_filters(empty_list, technologies=["python"])
        assert result == []
        
        result = filter_by_experience_level(empty_list, ["senior"])
        assert result == []
    
    def test_job_with_none_description(self):
        """Test job with None description."""
        job = Job(
            uid="none_desc",
            source="test",
            title="Developer",
            company="TestCo",
            url="https://example.com/none",
            description=None
        )
        
        # Should not crash
        assert india_remote_ok(job) is False  # Default behavior for non-remote
        assert not has_keyword_exclusions(job, ["test"])
        
        filtered = filter_by_technologies([job], ["python"])
        assert len(filtered) == 0  # No description means no tech match
    
    def test_job_with_empty_tags(self):
        """Test job with empty tags list."""
        job = Job(
            uid="empty_tags",
            source="test", 
            title="Python Developer",
            company="TestCo",
            url="https://example.com/empty",
            tags=[]
        )
        
        # Should still match based on title
        filtered = filter_by_technologies([job], ["python"])
        assert len(filtered) == 1