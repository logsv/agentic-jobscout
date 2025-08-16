"""Tests for job scoring functions."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from jobscout.models import Job
from jobscout.scoring import (
    _calculate_keyword_matches,
    _calculate_semantic_similarity,
    _extract_job_text,
    calculate_resume_job_similarity,
    fit_score,
    get_top_matches,
    job_uid,
    score_jobs_batch,
    skills_coverage,
    update_job_scores,
)


@pytest.fixture
def sample_jobs():
    """Create sample jobs for testing."""
    return [
        Job(
            uid="python_job",
            source="test",
            platform_id="123",
            title="Senior Python Developer",
            company="TechCorp",
            location="Remote",
            is_remote=True,
            url="https://example.com/python-job",
            description="We are looking for an experienced Python developer with Django, FastAPI, and PostgreSQL experience. You will work on building scalable web applications and APIs.",
            tags=["python", "django", "fastapi", "postgresql", "senior"]
        ),
        Job(
            uid="js_job",
            source="test", 
            platform_id="456",
            title="Frontend React Developer",
            company="WebCorp",
            location="San Francisco", 
            is_remote=False,
            url="https://example.com/react-job",
            description="Join our frontend team to build beautiful user interfaces with React, TypeScript, and modern CSS. Experience with state management and testing required.",
            tags=["react", "typescript", "css", "frontend"]
        ),
        Job(
            uid="fullstack_job",
            source="test",
            platform_id="789", 
            title="Full Stack Engineer",
            company="StartupCo",
            location="Remote",
            is_remote=True,
            url="https://example.com/fullstack-job",
            description="Full stack role working with Python backend (Django/Flask) and React frontend. Must have experience with databases and cloud deployment.",
            tags=["python", "react", "django", "flask", "fullstack", "aws"]
        ),
        Job(
            uid="devops_job",
            source="test",
            platform_id="101",
            title="DevOps Engineer", 
            company="CloudCorp",
            location="Remote",
            is_remote=True,
            url="https://example.com/devops-job",
            description="Looking for a DevOps engineer with Kubernetes, Docker, and AWS experience. Will manage CI/CD pipelines and infrastructure as code.",
            tags=["devops", "kubernetes", "docker", "aws", "terraform"]
        )
    ]


@pytest.fixture
def python_resume():
    """Sample resume for Python developer."""
    return """
    John Smith
    Senior Software Engineer
    
    EXPERIENCE:
    5+ years of Python development experience with Django and FastAPI frameworks.
    Built scalable web applications and REST APIs using PostgreSQL and Redis.
    Experience with containerization using Docker and deployment on AWS.
    
    SKILLS:
    - Python, Django, FastAPI, Flask
    - PostgreSQL, MongoDB, Redis
    - Docker, Kubernetes, AWS
    - Git, CI/CD, Testing (pytest, unittest)
    - React, JavaScript, HTML/CSS
    
    EDUCATION:
    B.S. Computer Science
    
    Led a team of 3 developers in building a microservices architecture.
    """


@pytest.fixture
def react_resume():
    """Sample resume for React developer."""
    return """
    Jane Doe
    Frontend Developer
    
    EXPERIENCE:
    3+ years of frontend development with React and TypeScript.
    Built responsive web applications with modern CSS and state management.
    Experience with testing frameworks and component libraries.
    
    SKILLS:
    - React, TypeScript, JavaScript
    - CSS, SASS, Styled Components
    - Redux, Context API, Zustand
    - Jest, React Testing Library
    - HTML, Responsive Design
    - Git, Webpack, Vite
    
    Created user interfaces for e-commerce and SaaS applications.
    """


@pytest.fixture 
def devops_resume():
    """Sample resume for DevOps engineer."""
    return """
    Mike Johnson
    DevOps Engineer
    
    EXPERIENCE:
    4+ years of DevOps and infrastructure management.
    Managed Kubernetes clusters and Docker containerization.
    Built CI/CD pipelines and infrastructure as code with Terraform.
    
    SKILLS:
    - Kubernetes, Docker, Helm
    - AWS, GCP, Azure
    - Terraform, Ansible, CloudFormation
    - Jenkins, GitLab CI, GitHub Actions
    - Monitoring: Prometheus, Grafana
    - Python, Bash scripting
    
    Reduced deployment time by 60% through automation.
    """


class TestJobUID:
    """Test job UID generation."""
    
    def test_job_uid_consistent(self):
        """Test that job UID is consistent for same job."""
        job = Job(
            uid="test",
            source="remotive",
            platform_id="12345",
            title="Developer",
            company="TestCorp",
            url="https://example.com/job"
        )
        
        uid1 = job_uid(job)
        uid2 = job_uid(job)
        
        assert uid1 == uid2
        assert len(uid1) == 64  # SHA256 hex length
    
    def test_job_uid_different_jobs(self):
        """Test that different jobs have different UIDs."""
        job1 = Job(
            uid="test1",
            source="remotive", 
            platform_id="12345",
            title="Developer",
            company="TestCorp",
            url="https://example.com/job1"
        )
        
        job2 = Job(
            uid="test2",
            source="remotive",
            platform_id="67890", 
            title="Developer",
            company="TestCorp",
            url="https://example.com/job2"
        )
        
        uid1 = job_uid(job1)
        uid2 = job_uid(job2)
        
        assert uid1 != uid2


class TestSkillsCoverage:
    """Test skills coverage calculation."""
    
    @patch('jobscout.scoring.get_sentence_transformer')
    def test_skills_coverage_perfect_match(self, mock_transformer):
        """Test skills coverage with perfect match."""
        # Mock the transformer
        mock_model = Mock()
        mock_model.encode.side_effect = [
            np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),  # Terms
            np.array([[0.1, 0.2, 0.3]])  # Text (matches first term exactly)
        ]
        mock_transformer.return_value = mock_model
        
        coverage = skills_coverage(["python", "django"], "python django developer")
        
        # Should be high coverage due to mocked similarity
        assert 0.0 <= coverage <= 1.0
        assert coverage > 0.0
    
    @patch('jobscout.scoring.get_sentence_transformer')
    def test_skills_coverage_no_match(self, mock_transformer):
        """Test skills coverage with no match."""
        # Mock the transformer with low similarity
        mock_model = Mock()
        mock_model.encode.side_effect = [
            np.array([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]]),  # Terms
            np.array([[0.1, 0.2, 0.3]])  # Text (low similarity)
        ]
        mock_transformer.return_value = mock_model
        
        coverage = skills_coverage(["python", "django"], "javascript react developer")
        
        assert 0.0 <= coverage <= 1.0
    
    def test_skills_coverage_empty_inputs(self):
        """Test skills coverage with empty inputs."""
        assert skills_coverage([], "some text") == 0.0
        assert skills_coverage(["python"], "") == 0.0
        assert skills_coverage([], "") == 0.0


class TestJobTextExtraction:
    """Test job text extraction."""
    
    def test_extract_job_text(self, sample_jobs):
        """Test job text extraction includes all fields."""
        job = sample_jobs[0]  # Python job
        
        text = _extract_job_text(job)
        
        assert job.title in text
        assert job.company in text
        assert job.description in text
        assert job.location in text
        assert "python" in text.lower()
        assert "django" in text.lower()
    
    def test_extract_job_text_missing_fields(self):
        """Test job text extraction with missing fields."""
        job = Job(
            uid="minimal",
            source="test",
            title="Developer",
            company="TestCorp", 
            url="https://example.com",
            description=None,
            location=None,
            tags=[]
        )
        
        text = _extract_job_text(job)
        
        assert "Developer" in text
        assert "TestCorp" in text
        assert text.strip()  # Should not be empty


class TestSemanticSimilarity:
    """Test semantic similarity calculation."""
    
    @patch('jobscout.scoring.get_sentence_transformer')
    def test_semantic_similarity_high(self, mock_transformer):
        """Test high semantic similarity."""
        # Mock high similarity
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])
        mock_transformer.return_value = mock_model
        
        similarity = _calculate_semantic_similarity("python developer", "python engineer")
        
        assert 0.0 <= similarity <= 1.0
        assert similarity > 0.8  # Should be high due to identical embeddings
    
    @patch('jobscout.scoring.get_sentence_transformer')
    def test_semantic_similarity_low(self, mock_transformer):
        """Test low semantic similarity."""
        # Mock low similarity
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        mock_transformer.return_value = mock_model
        
        similarity = _calculate_semantic_similarity("python developer", "chef cooking")
        
        assert 0.0 <= similarity <= 1.0
        assert similarity < 0.5  # Should be low due to orthogonal embeddings
    
    def test_semantic_similarity_empty_text(self):
        """Test semantic similarity with empty text."""
        assert _calculate_semantic_similarity("", "python developer") == 0.0
        assert _calculate_semantic_similarity("python developer", "") == 0.0
        assert _calculate_semantic_similarity("", "") == 0.0


class TestKeywordMatches:
    """Test keyword matching calculation."""
    
    def test_keyword_matches_with_skills(self):
        """Test keyword matching with skills overlap."""
        job_text = "python django developer position"
        resume_text = "experienced python developer with django framework"
        skills = ["python", "django", "javascript"]
        
        score = _calculate_keyword_matches(job_text, resume_text, skills)
        
        assert 0.0 <= score <= 1.0
        assert score > 0.0  # Should have some overlap
    
    def test_keyword_matches_no_overlap(self):
        """Test keyword matching with no overlap."""
        job_text = "java spring developer position"
        resume_text = "python django developer experience"
        skills = ["python", "django"]
        
        score = _calculate_keyword_matches(job_text, resume_text, skills)
        
        assert 0.0 <= score <= 1.0
        # Should be low but not zero due to "developer" overlap
    
    def test_keyword_matches_empty_skills(self):
        """Test keyword matching with empty skills."""
        job_text = "python developer position"
        resume_text = "python developer experience"
        skills = []
        
        score = _calculate_keyword_matches(job_text, resume_text, skills)
        
        assert 0.0 <= score <= 1.0
        assert score > 0.0  # Should have word overlap


class TestFitScore:
    """Test job fit scoring."""
    
    @patch('jobscout.scoring.get_sentence_transformer')
    def test_fit_score_good_match(self, mock_transformer, sample_jobs, python_resume):
        """Test fit score for good match."""
        # Mock high similarities
        mock_model = Mock()
        mock_model.encode.side_effect = [
            # For semantic similarity 
            np.array([[0.8, 0.2, 0.1], [0.8, 0.2, 0.1]]),
            # For skills coverage
            np.array([[0.9, 0.1, 0.0], [0.8, 0.2, 0.0], [0.7, 0.3, 0.0]]),  # Skills
            np.array([[0.9, 0.1, 0.0]])  # Job text
        ]
        mock_transformer.return_value = mock_model
        
        python_job = sample_jobs[0]
        score, label = fit_score(python_job, python_resume, ["python", "django", "fastapi"])
        
        assert 0.0 <= score <= 1.0
        assert label in ["Good", "Maybe", "No"]
        # With mocked high similarities, should get good score
        assert score > 0.5
    
    @patch('jobscout.scoring.get_sentence_transformer')
    def test_fit_score_poor_match(self, mock_transformer, sample_jobs, devops_resume):
        """Test fit score for poor match."""
        # Mock low similarities
        mock_model = Mock()
        mock_model.encode.side_effect = [
            # For semantic similarity
            np.array([[0.1, 0.2, 0.9], [0.9, 0.1, 0.1]]),  # Different embeddings
            # For skills coverage
            np.array([[0.1, 0.9, 0.0], [0.2, 0.8, 0.0]]),  # Skills
            np.array([[0.9, 0.1, 0.0]])  # Job text (different)
        ]
        mock_transformer.return_value = mock_model
        
        python_job = sample_jobs[0]  # Python job
        score, label = fit_score(python_job, devops_resume, ["kubernetes", "docker"])
        
        assert 0.0 <= score <= 1.0
        assert label in ["Good", "Maybe", "No"]
        # Should be low score for mismatch
    
    def test_fit_score_empty_resume(self, sample_jobs):
        """Test fit score with empty resume."""
        job = sample_jobs[0]
        score, label = fit_score(job, "", ["python"])
        
        assert score == 0.0
        assert label == "No"
    
    def test_fit_score_thresholds(self, sample_jobs):
        """Test fit score label thresholds."""
        job = sample_jobs[0]
        
        # Mock the internal functions to return specific scores
        with patch('jobscout.scoring._calculate_semantic_similarity', return_value=0.8):
            with patch('jobscout.scoring._calculate_keyword_matches', return_value=0.7):
                with patch('jobscout.scoring.skills_coverage', return_value=0.6):
                    score, label = fit_score(job, "test resume", ["python"])
                    
                    # Score should be weighted average: 0.8*0.4 + 0.7*0.35 + 0.6*0.25 = 0.715
                    expected_score = 0.8 * 0.4 + 0.7 * 0.35 + 0.6 * 0.25
                    assert abs(score - expected_score) < 0.01
                    
                    if score >= 0.72:
                        assert label == "Good"
                    elif score >= 0.55:
                        assert label == "Maybe" 
                    else:
                        assert label == "No"


class TestBatchScoring:
    """Test batch scoring functions."""
    
    @patch('jobscout.scoring.fit_score')
    def test_score_jobs_batch(self, mock_fit_score, sample_jobs, python_resume):
        """Test batch job scoring."""
        # Mock fit_score to return predictable results
        mock_fit_score.side_effect = [
            (0.85, "Good"),
            (0.60, "Maybe"), 
            (0.75, "Good"),
            (0.30, "No")
        ]
        
        results = score_jobs_batch(sample_jobs, python_resume, ["python", "django"])
        
        assert len(results) == len(sample_jobs)
        
        # Should be sorted by score descending
        scores = [score for _, score, _ in results]
        assert scores == sorted(scores, reverse=True)
        
        # Check that all jobs are included
        job_uids = [job.uid for job, _, _ in results]
        expected_uids = [job.uid for job in sample_jobs]
        assert set(job_uids) == set(expected_uids)
    
    @patch('jobscout.scoring.fit_score')
    def test_get_top_matches(self, mock_fit_score, sample_jobs, python_resume):
        """Test getting top job matches."""
        # Mock fit_score
        mock_fit_score.side_effect = [
            (0.85, "Good"),
            (0.60, "Maybe"),
            (0.75, "Good"), 
            (0.30, "No")
        ]
        
        top_jobs = get_top_matches(sample_jobs, python_resume, ["python"], limit=2)
        
        assert len(top_jobs) == 2
        # Should return top 2 jobs (highest scores)
    
    def test_score_jobs_batch_empty_list(self):
        """Test batch scoring with empty job list."""
        results = score_jobs_batch([], "resume", ["python"])
        assert results == []
    
    @patch('jobscout.scoring.fit_score')
    def test_update_job_scores(self, mock_fit_score, sample_jobs, python_resume):
        """Test updating job objects with scores."""
        # Mock fit_score
        mock_fit_score.side_effect = [
            (0.85, "Good"),
            (0.60, "Maybe"),
            (0.75, "Good"),
            (0.30, "No")
        ]
        
        # Jobs should not have scores initially
        for job in sample_jobs:
            job.score = None
            job.fit_label = None
        
        update_job_scores(sample_jobs, python_resume, ["python"])
        
        # Jobs should now have scores
        for job in sample_jobs:
            assert job.score is not None
            assert job.fit_label is not None
            assert 0.0 <= job.score <= 1.0
            assert job.fit_label in ["good", "maybe", "no"]


class TestResumeJobSimilarity:
    """Test detailed similarity calculation."""
    
    @patch('jobscout.scoring._calculate_semantic_similarity')
    @patch('jobscout.scoring._calculate_keyword_matches')
    def test_calculate_resume_job_similarity(self, mock_keyword, mock_semantic, sample_jobs, python_resume):
        """Test detailed similarity metrics calculation."""
        mock_semantic.return_value = 0.75
        mock_keyword.return_value = 0.65
        
        job = sample_jobs[0]
        metrics = calculate_resume_job_similarity(python_resume, job)
        
        assert 'semantic_similarity' in metrics
        assert 'keyword_overlap' in metrics
        assert 'job_uid' in metrics
        assert 'job_title' in metrics
        assert 'company' in metrics
        
        assert metrics['semantic_similarity'] == 0.75
        assert metrics['keyword_overlap'] == 0.65
        assert metrics['job_title'] == job.title
        assert metrics['company'] == job.company


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_job_with_none_fields(self):
        """Test scoring job with None fields."""
        job = Job(
            uid="minimal",
            source="test",
            title="Developer",
            company="TestCorp",
            url="https://example.com",
            description=None,
            location=None,
            tags=[]
        )
        
        # Should not crash
        text = _extract_job_text(job)
        assert text.strip()
        
        score, label = fit_score(job, "python developer", ["python"])
        assert 0.0 <= score <= 1.0
        assert label in ["Good", "Maybe", "No"]
    
    @patch('jobscout.scoring.get_sentence_transformer')
    def test_transformer_loading_error(self, mock_transformer):
        """Test handling of transformer loading errors."""
        mock_transformer.side_effect = Exception("Model loading failed")
        
        # Should handle gracefully
        coverage = skills_coverage(["python"], "python developer")
        assert coverage == 0.0
        
        similarity = _calculate_semantic_similarity("text1", "text2")
        assert similarity == 0.0
    
    def test_malformed_job_scoring(self):
        """Test scoring job with malformed data."""
        job = Job(
            uid="",  # Empty UID
            source="",
            title="",
            company="",
            url="https://example.com"
        )
        
        # Should handle gracefully
        score, label = fit_score(job, "resume text", ["skill"])
        assert score == 0.0  # Should be 0 for empty job
        assert label == "No"