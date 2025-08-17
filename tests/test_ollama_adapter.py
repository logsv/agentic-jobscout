"""Tests for Ollama adapter."""

import json
import pytest
from unittest.mock import Mock, patch

from jobscout.llm.ollama_adapter import (
    ollama_generate,
    ollama_chat,
    check_ollama_health,
    list_ollama_models,
    OllamaError
)


class TestOllamaGenerate:
    """Test ollama_generate function."""
    
    @patch('requests.post')
    def test_generate_success(self, mock_post):
        """Test successful text generation."""
        # Mock response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Generated text response"}
        mock_post.return_value = mock_response
        
        result = ollama_generate("Test prompt", "test-model", temperature=0.5)
        
        assert result == "Generated text response"
        mock_post.assert_called_once_with(
            "http://localhost:11434/api/generate",
            json={
                "model": "test-model",
                "prompt": "Test prompt",
                "options": {"temperature": 0.5},
                "stream": False
            },
            timeout=120
        )
    
    @patch('requests.post')
    def test_generate_with_json_mode(self, mock_post):
        """Test generation with JSON mode enabled."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": '{"key": "value"}'}
        mock_post.return_value = mock_response
        
        result = ollama_generate("Test prompt", "test-model", json_mode=True)
        
        assert result == '{"key": "value"}'
        # Check that format=json was added to payload
        call_args = mock_post.call_args
        payload = call_args[1]['json']
        assert payload['format'] == 'json'
    
    @patch('requests.post')
    def test_generate_connection_error(self, mock_post):
        """Test connection error handling."""
        import requests
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection failed")
        
        with pytest.raises(OllamaError) as exc_info:
            ollama_generate("Test prompt", "test-model")
        
        assert "Failed to connect to Ollama" in str(exc_info.value)
    
    @patch('requests.post')
    def test_generate_timeout_error(self, mock_post):
        """Test timeout error handling."""
        import requests
        mock_post.side_effect = requests.exceptions.Timeout("Request timed out")
        
        with pytest.raises(OllamaError) as exc_info:
            ollama_generate("Test prompt", "test-model")
        
        assert "Ollama request timed out" in str(exc_info.value)
    
    @patch('requests.post')
    def test_generate_http_error(self, mock_post):
        """Test HTTP error handling."""
        import requests
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("Server error")
        mock_post.return_value = mock_response
        
        with pytest.raises(OllamaError) as exc_info:
            ollama_generate("Test prompt", "test-model")
        
        assert "Ollama HTTP error" in str(exc_info.value)
    
    @patch('requests.post')
    def test_generate_empty_response(self, mock_post):
        """Test empty response handling."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": ""}
        mock_post.return_value = mock_response
        
        with pytest.raises(OllamaError) as exc_info:
            ollama_generate("Test prompt", "test-model")
        
        assert "Empty response from Ollama" in str(exc_info.value)


class TestOllamaChat:
    """Test ollama_chat function."""
    
    @patch('requests.post')
    def test_chat_success(self, mock_post):
        """Test successful chat completion."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Chat response"}
        }
        mock_post.return_value = mock_response
        
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"}
        ]
        
        result = ollama_chat(messages, "test-model", temperature=0.7)
        
        assert result == "Chat response"
        mock_post.assert_called_once_with(
            "http://localhost:11434/api/chat",
            json={
                "model": "test-model",
                "messages": messages,
                "options": {"temperature": 0.7},
                "stream": False
            },
            timeout=120
        )
    
    @patch('requests.post')
    def test_chat_connection_error(self, mock_post):
        """Test chat connection error handling."""
        import requests
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection failed")
        
        messages = [{"role": "user", "content": "Hello"}]
        
        with pytest.raises(OllamaError) as exc_info:
            ollama_chat(messages, "test-model")
        
        assert "Failed to connect to Ollama" in str(exc_info.value)
    
    @patch('requests.post')
    def test_chat_empty_response(self, mock_post):
        """Test empty chat response handling."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"message": {"content": ""}}
        mock_post.return_value = mock_response
        
        messages = [{"role": "user", "content": "Hello"}]
        
        with pytest.raises(OllamaError) as exc_info:
            ollama_chat(messages, "test-model")
        
        assert "Empty response from Ollama chat" in str(exc_info.value)


class TestOllamaHealth:
    """Test health check and utility functions."""
    
    @patch('requests.get')
    def test_health_check_success(self, mock_get):
        """Test successful health check."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        
        result = check_ollama_health()
        
        assert result is True
        mock_get.assert_called_once_with("http://localhost:11434/api/tags", timeout=5)
    
    @patch('requests.get')
    def test_health_check_failure(self, mock_get):
        """Test failed health check."""
        import requests
        mock_get.side_effect = requests.exceptions.ConnectionError("Connection failed")
        
        result = check_ollama_health()
        
        assert result is False
    
    @patch('requests.get')
    def test_list_models_success(self, mock_get):
        """Test successful model listing."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "models": [
                {"name": "llama3.1:8b"},
                {"name": "qwen2.5:3b"}
            ]
        }
        mock_get.return_value = mock_response
        
        result = list_ollama_models()
        
        assert result == ["llama3.1:8b", "qwen2.5:3b"]
        mock_get.assert_called_once_with("http://localhost:11434/api/tags", timeout=10)
    
    @patch('requests.get')
    def test_list_models_error(self, mock_get):
        """Test model listing error."""
        import requests
        mock_get.side_effect = requests.exceptions.ConnectionError("Connection failed")
        
        with pytest.raises(OllamaError) as exc_info:
            list_ollama_models()
        
        assert "Failed to list Ollama models" in str(exc_info.value)


class TestOllamaEnvironment:
    """Test environment configuration."""
    
    @patch.dict('os.environ', {'OLLAMA_BASE_URL': 'http://custom:8080'})
    @patch('requests.post')
    def test_custom_base_url(self, mock_post):
        """Test custom base URL from environment."""
        # Need to reload the module to pick up new env var
        import importlib
        from jobscout.llm import ollama_adapter
        importlib.reload(ollama_adapter)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Test"}
        mock_post.return_value = mock_response
        
        ollama_adapter.ollama_generate("Test", "model")
        
        # Check that custom URL was used
        call_args = mock_post.call_args
        assert call_args[0][0] == "http://custom:8080/api/generate"