"""Tests for cover letter generation."""

import os
from unittest.mock import Mock, patch

import pytest

from jobscout.letters import (
    CoverLetterError,
    compose_prompt,
    generate_batch_cover_letters,
    generate_cover_letter,
    get_cover_letter_stats,
    validate_cover_letter,
)
from jobscout.llm_adapters import LLMAdapter, LLMError, StubLLMAdapter
from jobscout.models import Job


@pytest.fixture
def sample_job():
    """Create sample job for testing."""
    return Job(
        uid="test_job_123",
        source="test",
        platform_id="123",
        title="Senior Python Developer",
        company="TechCorp",
        location="Remote",
        is_remote=True,
        url="https://example.com/job",
        description="""We are looking for a Senior Python Developer to join our team. 
        The ideal candidate will have 5+ years of experience with Python, Django, 
        and building scalable web applications. You will work on our core platform 
        and collaborate with cross-functional teams.""",
        tags=["python", "django", "senior"]
    )


@pytest.fixture
def sample_skills():
    """Sample candidate skills."""
    return ["Python", "Django", "FastAPI", "PostgreSQL", "AWS", "Docker"]


@pytest.fixture
def sample_resume_bullets():
    """Sample resume bullet points."""
    return [
        "Led development of microservices architecture serving 1M+ users",
        "Built scalable REST APIs using Django and FastAPI",
        "Reduced system latency by 40% through database optimization",
        "Mentored team of 3 junior developers",
        "Deployed applications on AWS using Docker and Kubernetes"
    ]


@pytest.fixture
def mock_llm():
    """Mock LLM adapter for testing."""
    llm = Mock(spec=LLMAdapter)
    llm.is_available.return_value = True
    llm.generate.return_value = """Dear Hiring Manager,

I am excited to apply for the Senior Python Developer position at TechCorp. With over 5 years of experience in Python development and a proven track record of building scalable web applications, I am confident I would be a valuable addition to your team.

In my previous role, I led the development of a microservices architecture that serves over 1 million users daily. I have extensive experience with Django and FastAPI, and have successfully built and deployed REST APIs that handle high-traffic loads. Additionally, I reduced system latency by 40% through strategic database optimization, demonstrating my ability to improve performance at scale.

I am particularly drawn to TechCorp's innovative approach to technology and would love the opportunity to contribute to your core platform development. My experience with AWS, Docker, and mentoring junior developers aligns well with your team's needs.

Thank you for considering my application. I look forward to discussing how my technical expertise and leadership experience can contribute to TechCorp's continued success.

Best regards,"""
    
    return llm


class TestComposePrompt:
    """Test prompt composition."""
    
    def test_compose_prompt_with_all_fields(self, sample_job, sample_skills, sample_resume_bullets):
        """Test prompt composition with all fields provided."""
        prompt = compose_prompt(sample_job, sample_skills, sample_resume_bullets)
        
        # Check that all key information is included
        assert sample_job.title in prompt
        assert sample_job.company in prompt
        assert sample_job.location in prompt
        assert "Python" in prompt
        assert "Django" in prompt
        assert "microservices architecture" in prompt
        assert "Dear Hiring Manager" in prompt
        
        # Check structure
        assert "**Job Details:**" in prompt
        assert "**Candidate Skills:**" in prompt
        assert "**Key Achievements" in prompt
        assert "**Instructions:**" in prompt
    
    def test_compose_prompt_with_empty_skills(self, sample_job, sample_resume_bullets):
        """Test prompt composition with empty skills list."""
        prompt = compose_prompt(sample_job, [], sample_resume_bullets)
        
        assert "various technical skills" in prompt
        assert sample_job.title in prompt
    
    def test_compose_prompt_with_empty_bullets(self, sample_job, sample_skills):
        """Test prompt composition with empty resume bullets."""
        prompt = compose_prompt(sample_job, sample_skills, [])
        
        assert "Strong technical background" in prompt
        assert "Python" in prompt
    
    def test_compose_prompt_limits_description_length(self, sample_skills, sample_resume_bullets):
        """Test that long job descriptions are truncated."""
        long_description = "A" * 1500  # Very long description
        
        job = Job(
            uid="long_desc_job",
            source="test",
            title="Developer",
            company="TestCorp",
            url="https://example.com",
            description=long_description
        )
        
        prompt = compose_prompt(job, sample_skills, sample_resume_bullets)
        
        # Should be truncated with ellipsis
        assert "..." in prompt
        assert len(prompt) < len(long_description) + 500  # Significantly shorter
    
    def test_compose_prompt_limits_resume_bullets(self, sample_job, sample_skills):
        """Test that resume bullets are limited to 5."""
        many_bullets = [f"Achievement {i}" for i in range(10)]
        
        prompt = compose_prompt(sample_job, sample_skills, many_bullets)
        
        # Should only include first 5
        assert "Achievement 0" in prompt
        assert "Achievement 4" in prompt
        assert "Achievement 5" not in prompt


class TestGenerateCoverLetter:
    """Test cover letter generation."""
    
    def test_generate_cover_letter_success(self, mock_llm, sample_job, sample_skills, sample_resume_bullets):
        """Test successful cover letter generation."""
        cover_letter = generate_cover_letter(
            llm=mock_llm,
            job=sample_job,
            skills=sample_skills,
            resume_bullets=sample_resume_bullets
        )
        
        assert len(cover_letter) > 100
        assert "Dear Hiring Manager" in cover_letter
        assert sample_job.company in cover_letter
        assert sample_job.title in cover_letter
        
        # Verify LLM was called
        mock_llm.generate.assert_called_once()
    
    def test_generate_cover_letter_auto_detect_llm(self, sample_job, sample_skills, sample_resume_bullets):
        """Test cover letter generation with auto-detected LLM."""
        with patch('jobscout.letters.get_llm_adapter') as mock_get_llm:
            mock_llm = Mock(spec=LLMAdapter)
            mock_llm.is_available.return_value = True
            mock_llm.generate.return_value = "Generated cover letter content"
            mock_get_llm.return_value = mock_llm
            
            cover_letter = generate_cover_letter(
                llm=None,  # Should auto-detect
                job=sample_job,
                skills=sample_skills,
                resume_bullets=sample_resume_bullets
            )
            
            assert "Generated cover letter content" in cover_letter
            mock_get_llm.assert_called_once()
    
    def test_generate_cover_letter_fallback_on_llm_error(self, sample_job, sample_skills, sample_resume_bullets):
        """Test fallback to template when LLM fails."""
        failing_llm = Mock(spec=LLMAdapter)
        failing_llm.is_available.return_value = True
        failing_llm.generate.side_effect = LLMError("API Error")
        
        cover_letter = generate_cover_letter(
            llm=failing_llm,
            job=sample_job,
            skills=sample_skills,
            resume_bullets=sample_resume_bullets,
            fallback_on_error=True
        )
        
        # Should get fallback template
        assert len(cover_letter) > 100
        assert sample_job.company in cover_letter
        assert sample_job.title in cover_letter
        assert "template cover letter" in cover_letter.lower()
    
    def test_generate_cover_letter_no_fallback_raises_error(self, sample_job, sample_skills, sample_resume_bullets):
        """Test that disabling fallback raises error on LLM failure."""
        failing_llm = Mock(spec=LLMAdapter)
        failing_llm.is_available.return_value = True
        failing_llm.generate.side_effect = LLMError("API Error")
        
        with pytest.raises(CoverLetterError, match="Cover letter generation failed"):
            generate_cover_letter(
                llm=failing_llm,
                job=sample_job,
                skills=sample_skills,
                resume_bullets=sample_resume_bullets,
                fallback_on_error=False
            )
    
    def test_generate_cover_letter_too_short_response(self, sample_job, sample_skills, sample_resume_bullets):
        """Test handling of too-short LLM responses."""
        short_llm = Mock(spec=LLMAdapter)
        short_llm.is_available.return_value = True
        short_llm.generate.return_value = "Too short"  # Less than 100 chars
        
        cover_letter = generate_cover_letter(
            llm=short_llm,
            job=sample_job,
            skills=sample_skills,
            resume_bullets=sample_resume_bullets,
            fallback_on_error=True
        )
        
        # Should fall back to template
        assert len(cover_letter) > 100
        assert "template cover letter" in cover_letter.lower()
    
    @patch.dict(os.environ, {"DISABLE_COVER_LETTERS": "true"})
    def test_generate_cover_letter_disabled_by_env(self, mock_llm, sample_job, sample_skills, sample_resume_bullets):
        """Test that cover letter generation can be disabled by environment variable."""
        cover_letter = generate_cover_letter(
            llm=mock_llm,
            job=sample_job,
            skills=sample_skills,
            resume_bullets=sample_resume_bullets
        )
        
        # Should return fallback without calling LLM
        assert "template cover letter" in cover_letter.lower()
        mock_llm.generate.assert_not_called()


class TestBatchGeneration:
    """Test batch cover letter generation."""
    
    def test_generate_batch_cover_letters(self, mock_llm, sample_skills, sample_resume_bullets):
        """Test batch generation of cover letters."""
        jobs = [
            Job(uid="job1", source="test", title="Python Dev", company="Co1", url="https://ex.com/1"),
            Job(uid="job2", source="test", title="JS Dev", company="Co2", url="https://ex.com/2"),
        ]
        
        # Mock different responses for each job
        mock_llm.generate.side_effect = [
            "Cover letter for Python Dev at Co1",
            "Cover letter for JS Dev at Co2"
        ]
        
        results = generate_batch_cover_letters(
            jobs=jobs,
            skills=sample_skills,
            resume_bullets=sample_resume_bullets,
            llm=mock_llm
        )
        
        assert len(results) == 2
        assert "job1" in results
        assert "job2" in results
        assert "Co1" in results["job1"]
        assert "Co2" in results["job2"]
        
        # Should have called LLM twice
        assert mock_llm.generate.call_count == 2
    
    def test_generate_batch_empty_jobs(self, mock_llm, sample_skills, sample_resume_bullets):
        """Test batch generation with empty job list."""
        results = generate_batch_cover_letters(
            jobs=[],
            skills=sample_skills,
            resume_bullets=sample_resume_bullets,
            llm=mock_llm
        )
        
        assert results == {}
        mock_llm.generate.assert_not_called()
    
    def test_generate_batch_llm_failure_fallback(self, sample_skills, sample_resume_bullets):
        """Test batch generation with LLM adapter failure."""
        jobs = [
            Job(uid="job1", source="test", title="Dev", company="TestCo", url="https://ex.com/1")
        ]
        
        with patch('jobscout.letters.get_llm_adapter') as mock_get_llm:
            mock_get_llm.side_effect = LLMError("No LLM available")
            
            results = generate_batch_cover_letters(
                jobs=jobs,
                skills=sample_skills,
                resume_bullets=sample_resume_bullets,
                llm=None
            )
            
            assert len(results) == 1
            assert "job1" in results
            assert "template cover letter" in results["job1"].lower()


class TestCoverLetterValidation:
    """Test cover letter validation."""
    
    def test_validate_cover_letter_valid(self, sample_job):
        """Test validation of a good cover letter."""
        good_letter = f"""Dear Hiring Manager,

I am excited to apply for the {sample_job.title} position at {sample_job.company}. 
With my extensive experience in Python development, I am confident I would be a 
valuable addition to your team.

My background includes building scalable web applications and working with 
cross-functional teams to deliver high-quality software solutions. I am 
particularly interested in this role because of the opportunity to work on 
challenging technical problems.

Thank you for considering my application. I look forward to discussing how 
my skills and experience can contribute to your team's success.

Best regards,"""
        
        is_valid, issues = validate_cover_letter(good_letter, sample_job)
        
        assert is_valid is True
        assert len(issues) == 0
    
    def test_validate_cover_letter_missing_company(self, sample_job):
        """Test validation when company name is missing."""
        letter_no_company = """Dear Hiring Manager,

I am excited to apply for this Senior Python Developer position. 
I have extensive experience and would love to join your team.

Best regards,"""
        
        is_valid, issues = validate_cover_letter(letter_no_company, sample_job)
        
        assert is_valid is False
        assert any("Company name" in issue for issue in issues)
    
    def test_validate_cover_letter_too_short(self, sample_job):
        """Test validation of too-short cover letter."""
        short_letter = "Hi, I want this job."
        
        is_valid, issues = validate_cover_letter(short_letter, sample_job)
        
        assert is_valid is False
        assert any("too short" in issue for issue in issues)
    
    def test_validate_cover_letter_with_placeholders(self, sample_job):
        """Test validation when placeholders are present."""
        letter_with_placeholder = f"""Dear Hiring Manager,

I am interested in the {sample_job.title} position at {sample_job.company}.
Please find my resume attached. I look forward to hearing from you.

Best regards,
[Your Name]"""
        
        is_valid, issues = validate_cover_letter(letter_with_placeholder, sample_job)
        
        assert is_valid is False
        assert any("placeholder text" in issue for issue in issues)
    
    def test_validate_cover_letter_too_generic(self, sample_job):
        """Test validation when cover letter is too generic."""
        generic_letter = f"""Dear Hiring Manager,

I am writing to apply for the {sample_job.title} position at {sample_job.company}.
Please find my resume attached. I look forward to hearing from you.

Best regards,"""
        
        is_valid, issues = validate_cover_letter(generic_letter, sample_job)
        
        assert is_valid is False
        assert any("generic phrases" in issue for issue in issues)


class TestCoverLetterStats:
    """Test cover letter statistics."""
    
    def test_get_cover_letter_stats(self):
        """Test getting statistics for cover letter."""
        sample_letter = """Dear Hiring Manager,

I am excited to apply for this position. I have relevant experience.
My background includes software development and project management.

Thank you for your consideration.

Best regards,"""
        
        stats = get_cover_letter_stats(sample_letter)
        
        assert "character_count" in stats
        assert "word_count" in stats
        assert "paragraph_count" in stats
        assert "sentence_count" in stats
        assert "avg_sentence_length" in stats
        
        assert stats["character_count"] > 0
        assert stats["word_count"] > 0
        assert stats["paragraph_count"] >= 2  # At least greeting and body
        assert stats["sentence_count"] >= 3
        assert stats["avg_sentence_length"] > 0
    
    def test_get_cover_letter_stats_empty(self):
        """Test statistics for empty cover letter."""
        stats = get_cover_letter_stats("")
        
        assert stats["character_count"] == 0
        assert stats["word_count"] == 0
        assert stats["paragraph_count"] == 0
        assert stats["sentence_count"] == 0


class TestLLMAdapterIntegration:
    """Test LLM adapter integration."""
    
    def test_stub_llm_adapter_integration(self, sample_job, sample_skills, sample_resume_bullets):
        """Test integration with stub LLM adapter."""
        stub_llm = StubLLMAdapter()
        
        cover_letter = generate_cover_letter(
            llm=stub_llm,
            job=sample_job,
            skills=sample_skills,
            resume_bullets=sample_resume_bullets
        )
        
        assert len(cover_letter) > 100
        assert "Dear Hiring Manager" in cover_letter
        assert "generated cover letter template" in cover_letter.lower()
    
    @patch.dict(os.environ, {"DISABLE_LLM_GENERATION": "true"})
    def test_llm_generation_disabled_by_env(self, sample_job, sample_skills, sample_resume_bullets):
        """Test that LLM generation can be disabled by environment."""
        with patch('jobscout.letters.get_llm_adapter') as mock_get_llm:
            # Should not even try to get LLM adapter when disabled
            stub_llm = StubLLMAdapter()
            mock_get_llm.return_value = stub_llm
            
            cover_letter = generate_cover_letter(
                llm=None,
                job=sample_job,
                skills=sample_skills,
                resume_bullets=sample_resume_bullets
            )
            
            # Should return stub response without calling LLM
            assert "generated cover letter template" in cover_letter.lower()


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_generate_cover_letter_minimal_job(self, mock_llm):
        """Test cover letter generation with minimal job information."""
        minimal_job = Job(
            uid="minimal",
            source="test",
            title="Developer",
            company="TestCo",
            url="https://example.com",
            description=None,
            location=None
        )
        
        cover_letter = generate_cover_letter(
            llm=mock_llm,
            job=minimal_job,
            skills=[],
            resume_bullets=[]
        )
        
        # Should still work with minimal information
        assert len(cover_letter) > 0
        mock_llm.generate.assert_called_once()
    
    def test_compose_prompt_with_none_values(self):
        """Test prompt composition with None values."""
        job = Job(
            uid="none_job",
            source="test",
            title="Developer",
            company="TestCo",
            url="https://example.com",
            description=None,
            location=None
        )
        
        prompt = compose_prompt(job, None, None)
        
        # Should handle None values gracefully
        assert "Developer" in prompt
        assert "TestCo" in prompt
        assert "various technical skills" in prompt
        assert "Strong technical background" in prompt