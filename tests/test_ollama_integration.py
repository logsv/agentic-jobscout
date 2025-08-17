"""Tests for Ollama integration with letters and resume parser."""

import json
import pytest
from unittest.mock import Mock, patch

from jobscout.letters import generate_cover_letter, cover_letter_messages
from jobscout.resume_parser import resume_to_json
from jobscout.models import Job


class TestLettersOllamaIntegration:
    """Test cover letter generation with Ollama."""
    
    def test_cover_letter_messages_format(self):
        """Test message format for Ollama chat API."""
        job = Job(
            uid="test123",
            title="Senior Python Developer",
            company="TechCorp",
            description="Python development role",
            url="https://example.com/job",
            platform_id="123",
            source="test",
            tags=["python", "django", "aws"],
            location="Remote"
        )
        
        skills = ["Python", "Django", "AWS"]
        bullets = ["Built scalable apps", "Reduced response time by 60%"]
        
        messages = cover_letter_messages(job, skills, bullets)
        
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        
        # Check system message content
        system_content = messages[0]["content"]
        assert "150 words" in system_content
        assert "precise" in system_content
        
        # Check user message content
        user_content = messages[1]["content"]
        assert "Senior Python Developer" in user_content
        assert "TechCorp" in user_content
        assert "Python, Django, AWS" in user_content
        assert "Built scalable apps" in user_content
    
    @patch.dict('os.environ', {'LETTER_MODEL': 'llama3.1:8b'})
    @patch('jobscout.letters.check_ollama_health')
    @patch('jobscout.letters.ollama_chat')
    def test_generate_cover_letter_with_ollama(self, mock_chat, mock_health):
        """Test cover letter generation using Ollama."""
        mock_health.return_value = True
        mock_chat.return_value = "Dear Hiring Manager,\n\nI am excited about the Senior Python Developer position at TechCorp..."
        
        job = Job(
            uid="test123",
            title="Senior Python Developer",
            company="TechCorp",
            description="Python development role",
            url="https://example.com/job",
            platform_id="123",
            source="test",
            tags=["python"],
            location="Remote"
        )
        
        result = generate_cover_letter(
            llm=None,
            job=job,
            skills=["Python"],
            resume_bullets=["Built applications"]
        )
        
        assert "Dear Hiring Manager" in result
        assert "TechCorp" in result
        mock_chat.assert_called_once()
        
        # Check that the right model was used
        call_args = mock_chat.call_args
        assert call_args[1]['model'] == 'llama3.1:8b'
        assert call_args[1]['temperature'] == 0.3
    
    @patch.dict('os.environ', {'LETTER_MODEL': 'llama3.1:8b'})
    @patch('jobscout.letters.check_ollama_health')
    @patch('jobscout.letters.ollama_chat')
    @patch('jobscout.letters.get_llm_adapter')
    def test_generate_cover_letter_ollama_fallback(self, mock_adapter, mock_chat, mock_health):
        """Test fallback when Ollama fails."""
        mock_health.return_value = True
        mock_chat.side_effect = Exception("Ollama connection failed")
        
        # Mock fallback LLM adapter
        mock_llm = Mock()
        mock_llm.generate.return_value = "Fallback cover letter content"
        mock_adapter.return_value = mock_llm
        
        job = Job(
            uid="test123",
            title="Python Developer",
            company="TestCorp",
            description="Python role",
            url="https://example.com/job",
            platform_id="123",
            source="test",
            location="Remote"
        )
        
        result = generate_cover_letter(
            llm=None,
            job=job,
            skills=["Python"],
            resume_bullets=["Built apps"]
        )
        
        assert result == "Fallback cover letter content"
        mock_chat.assert_called_once()  # Ollama was tried
        mock_llm.generate.assert_called_once()  # Fallback was used


class TestResumeParserOllamaIntegration:
    """Test resume parsing with Ollama."""
    
    @patch('jobscout.resume_parser.ollama_generate')
    def test_resume_to_json_success(self, mock_generate):
        """Test successful resume parsing with Ollama."""
        # Mock Ollama response with valid JSON
        mock_response = json.dumps({
            "name": "John Doe",
            "email": "john@example.com",
            "skills": {
                "primary": ["Python", "Django"],
                "secondary": ["AWS"],
                "tools": ["Git"]
            },
            "experience": [{
                "company": "TechCorp",
                "role": "Developer",
                "start": "2020",
                "end": "2023",
                "bullets": ["Built applications", "Improved performance"]
            }],
            "education": [],
            "certifications": [],
            "achievements": []
        })
        mock_generate.return_value = mock_response
        
        resume_text = "John Doe\nPython Developer\nExperience: TechCorp 2020-2023"
        
        result = resume_to_json(resume_text, model="qwen2.5:3b")
        
        assert result["name"] == "John Doe"
        assert result["email"] == "john@example.com"
        assert "Python" in result["skills"]["primary"]
        assert len(result["experience"]) == 1
        assert result["experience"][0]["company"] == "TechCorp"
        
        # Check that ollama_generate was called with correct parameters
        mock_generate.assert_called_once()
        call_args = mock_generate.call_args
        assert call_args[1]['model'] == "qwen2.5:3b"
        assert call_args[1]['json_mode'] is True
        assert call_args[1]['temperature'] == 0.1
    
    @patch('jobscout.resume_parser.ollama_generate')
    def test_resume_to_json_with_extra_text(self, mock_generate):
        """Test parsing when LLM returns JSON with extra text."""
        # Mock response with extra text around JSON
        mock_response = '''Here is the extracted information:
        
        {
            "name": "Jane Smith",
            "email": "jane@example.com",
            "skills": {"primary": ["JavaScript"], "secondary": [], "tools": []},
            "experience": [],
            "education": [],
            "certifications": [],
            "achievements": []
        }
        
        This completes the extraction.'''
        
        mock_generate.return_value = mock_response
        
        resume_text = "Jane Smith\nJavaScript Developer"
        
        result = resume_to_json(resume_text)
        
        assert result["name"] == "Jane Smith"
        assert result["email"] == "jane@example.com"
        assert "JavaScript" in result["skills"]["primary"]
    
    @patch('jobscout.resume_parser.ollama_generate')
    def test_resume_to_json_ollama_error(self, mock_generate):
        """Test handling of Ollama errors."""
        from jobscout.llm.ollama_adapter import OllamaError
        
        mock_generate.side_effect = OllamaError("Connection failed")
        
        resume_text = "Test resume"
        
        with pytest.raises(Exception) as exc_info:
            resume_to_json(resume_text)
        
        assert "Failed to parse resume with Ollama" in str(exc_info.value)
    
    @patch.dict('os.environ', {'PARSER_MODEL': 'custom-model:latest'})
    @patch('jobscout.resume_parser.ollama_generate')
    def test_resume_parser_uses_env_model(self, mock_generate):
        """Test that resume parser uses PARSER_MODEL from environment."""
        mock_generate.return_value = '{"name": "Test", "skills": {"primary": [], "secondary": [], "tools": []}, "experience": [], "education": [], "certifications": [], "achievements": []}'
        
        resume_text = "Test resume"
        resume_to_json(resume_text)  # Don't specify model, should use env
        
        call_args = mock_generate.call_args
        assert call_args[1]['model'] == 'custom-model:latest'


class TestOllamaErrorHandling:
    """Test error handling across the integration."""
    
    @patch('jobscout.letters.check_ollama_health')
    def test_letters_when_ollama_unavailable(self, mock_health):
        """Test that letters fall back gracefully when Ollama is unavailable."""
        mock_health.return_value = False
        
        job = Job(
            uid="test123",
            title="Developer",
            company="TestCorp",
            description="Dev role",
            url="https://example.com/job",
            platform_id="123",
            source="test",
            location="Remote"
        )
        
        # Should fall back to template without throwing errors
        result = generate_cover_letter(
            llm=None,
            job=job,
            skills=["Python"],
            resume_bullets=["Built apps"],
            fallback_on_error=True
        )
        
        # Should get fallback template
        assert "Dear Hiring Manager" in result
        assert "TestCorp" in result
    
    @patch.dict('os.environ', {}, clear=True)  # Clear LETTER_MODEL
    @patch('jobscout.letters.get_llm_adapter')
    def test_letters_without_letter_model_env(self, mock_adapter):
        """Test letters when LETTER_MODEL is not set."""
        mock_llm = Mock()
        mock_llm.generate.return_value = "Generated by regular LLM adapter"
        mock_adapter.return_value = mock_llm
        
        job = Job(
            uid="test123",
            title="Developer",
            company="TestCorp",
            description="Dev role",
            url="https://example.com/job",
            platform_id="123",
            source="test",
            location="Remote"
        )
        
        result = generate_cover_letter(
            llm=None,
            job=job,
            skills=["Python"],
            resume_bullets=["Built apps"]
        )
        
        assert result == "Generated by regular LLM adapter"
        mock_llm.generate.assert_called_once()