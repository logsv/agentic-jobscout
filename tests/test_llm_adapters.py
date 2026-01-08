"""Tests for LLM adapters."""

import os
import sys
from unittest.mock import Mock, patch, MagicMock

# Mock optional dependencies
sys.modules["openai"] = MagicMock()
sys.modules["anthropic"] = MagicMock()

import pytest

from jobscout.llm_adapters import (
    ClaudeAdapter,
    LLMError,
    OllamaAdapter,
    OpenAIAdapter,
    StubLLMAdapter,
    get_llm_adapter,
    test_llm_adapter,
)


class TestStubLLMAdapter:
    """Test stub LLM adapter."""
    
    def test_stub_generate(self):
        """Test stub generation."""
        adapter = StubLLMAdapter()
        response = adapter.generate("Test prompt")
        
        assert len(response) > 100
        assert "Dear Hiring Manager" in response
        assert "generated cover letter template" in response.lower()
    
    def test_stub_is_available(self):
        """Test stub availability."""
        adapter = StubLLMAdapter()
        assert adapter.is_available() is True


class TestOpenAIAdapter:
    """Test OpenAI adapter."""
    
    def test_openai_is_available_with_key(self):
        """Test OpenAI availability when API key is present."""
        adapter = OpenAIAdapter(api_key="test-key")
        assert adapter.is_available() is True
    
    def test_openai_is_available_without_key(self):
        """Test OpenAI availability when API key is missing."""
        adapter = OpenAIAdapter(api_key=None)
        assert adapter.is_available() is False
    
    @patch.dict(os.environ, {"OPENAI_API_KEY": "env-test-key"})
    def test_openai_uses_env_key(self):
        """Test that OpenAI adapter uses environment variable."""
        adapter = OpenAIAdapter()
        assert adapter.api_key == "env-test-key"
        assert adapter.is_available() is True
    
    @patch('openai.OpenAI')
    def test_openai_generate_success(self, mock_openai_class):
        """Test successful OpenAI generation."""
        # Mock the OpenAI client
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Generated response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        adapter = OpenAIAdapter(api_key="test-key")
        response = adapter.generate("Test prompt")
        
        assert response == "Generated response"
        mock_client.chat.completions.create.assert_called_once()
    
    def test_openai_generate_no_key(self):
        """Test OpenAI generation without API key."""
        adapter = OpenAIAdapter(api_key=None)
        
        with pytest.raises(LLMError, match="OpenAI API key not configured"):
            adapter.generate("Test prompt")
    
    @patch('openai.OpenAI')
    def test_openai_generate_api_error(self, mock_openai_class):
        """Test OpenAI generation with API error."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        mock_openai_class.return_value = mock_client
        
        adapter = OpenAIAdapter(api_key="test-key")
        
        with pytest.raises(LLMError, match="OpenAI generation failed"):
            adapter.generate("Test prompt")
    
    def test_openai_import_error(self):
        """Test OpenAI adapter when package not installed."""
        # We need to unmock openai for this test
        with patch.dict(sys.modules):
            sys.modules.pop('openai', None)
            # Ensure it really raises ImportError
            with patch('builtins.__import__', side_effect=ImportError):
                adapter = OpenAIAdapter(api_key="test-key")
                
                with pytest.raises(LLMError, match="OpenAI package not installed"):
                    adapter.generate("Test prompt")


class TestClaudeAdapter:
    """Test Claude adapter."""
    
    def test_claude_is_available_with_key(self):
        """Test Claude availability when API key is present."""
        adapter = ClaudeAdapter(api_key="test-key")
        assert adapter.is_available() is True
    
    def test_claude_is_available_without_key(self):
        """Test Claude availability when API key is missing."""
        adapter = ClaudeAdapter(api_key=None)
        assert adapter.is_available() is False
    
    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": "env-test-key"})
    def test_claude_uses_env_key(self):
        """Test that Claude adapter uses environment variable."""
        adapter = ClaudeAdapter()
        assert adapter.api_key == "env-test-key"
        assert adapter.is_available() is True
    
    @patch('anthropic.Anthropic')
    def test_claude_generate_success(self, mock_anthropic_class):
        """Test successful Claude generation."""
        # Mock the Anthropic client
        mock_client = Mock()
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "Generated response"
        mock_client.messages.create.return_value = mock_response
        mock_anthropic_class.return_value = mock_client
        
        adapter = ClaudeAdapter(api_key="test-key")
        response = adapter.generate("Test prompt")
        
        assert response == "Generated response"
        mock_client.messages.create.assert_called_once()
    
    def test_claude_generate_no_key(self):
        """Test Claude generation without API key."""
        adapter = ClaudeAdapter(api_key=None)
        
        with pytest.raises(LLMError, match="Claude API key not configured"):
            adapter.generate("Test prompt")
    
    def test_claude_import_error(self):
        """Test Claude adapter when package not installed."""
        with patch.dict(sys.modules):
            sys.modules.pop('anthropic', None)
            with patch('builtins.__import__', side_effect=ImportError):
                adapter = ClaudeAdapter(api_key="test-key")
                
                with pytest.raises(LLMError, match="Anthropic package not installed"):
                    adapter.generate("Test prompt")


class TestOllamaAdapter:
    """Test Ollama adapter."""
    
    @patch('jobscout.llm.ollama_adapter.requests.get')
    def test_ollama_is_available_success(self, mock_get):
        """Test Ollama availability when service is running."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        
        adapter = OllamaAdapter()
        assert adapter.is_available() is True
    
    @patch('jobscout.llm.ollama_adapter.requests.get')
    def test_ollama_is_available_failure(self, mock_get):
        """Test Ollama availability when service is not running."""
        mock_get.side_effect = Exception("Connection failed")
        
        adapter = OllamaAdapter()
        assert adapter.is_available() is False
    
    @patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://custom:11434", "OLLAMA_MODEL": "custom-model"})
    def test_ollama_uses_env_config(self):
        """Test that Ollama adapter uses environment variables."""
        adapter = OllamaAdapter()
        assert adapter.base_url == "http://custom:11434"
        assert adapter.model == "custom-model"
    
    @patch('jobscout.llm.ollama_adapter.requests.post')
    @patch('jobscout.llm.ollama_adapter.requests.get')
    def test_ollama_generate_success(self, mock_get, mock_post):
        """Test successful Ollama generation."""
        # Mock availability check
        mock_get.return_value.status_code = 200
        
        # Mock generation
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {"response": "Generated response"}
        mock_post.return_value = mock_response
        
        adapter = OllamaAdapter()
        response = adapter.generate("Test prompt")
        
        assert response == "Generated response"
        mock_post.assert_called_once()
    
    @patch('jobscout.llm.ollama_adapter.requests.get')
    def test_ollama_generate_not_available(self, mock_get):
        """Test Ollama generation when service not available."""
        mock_get.side_effect = Exception("Connection failed")
        
        adapter = OllamaAdapter()
        
        with pytest.raises(LLMError, match="Ollama not available"):
            adapter.generate("Test prompt")
    
    @patch('jobscout.llm.ollama_adapter.requests.post')
    @patch('jobscout.llm.ollama_adapter.requests.get')
    def test_ollama_generate_api_error(self, mock_get, mock_post):
        """Test Ollama generation with API error."""
        # Mock availability check
        mock_get.return_value.status_code = 200
        
        # Mock API error
        mock_post.side_effect = Exception("API Error")
        
        adapter = OllamaAdapter()
        
        with pytest.raises(LLMError, match="Ollama generation failed"):
            adapter.generate("Test prompt")


class TestGetLLMAdapter:
    """Test LLM adapter selection."""
    
    @patch.dict(os.environ, {"DISABLE_LLM_GENERATION": "true"})
    def test_get_llm_adapter_disabled(self):
        """Test getting adapter when LLM generation is disabled."""
        adapter = get_llm_adapter()
        assert isinstance(adapter, StubLLMAdapter)
    
    def test_get_llm_adapter_specific_stub(self):
        """Test getting specific stub adapter."""
        adapter = get_llm_adapter("stub")
        assert isinstance(adapter, StubLLMAdapter)
    
    def test_get_llm_adapter_specific_openai_available(self):
        """Test getting specific OpenAI adapter when available."""
        with patch.object(OpenAIAdapter, 'is_available', return_value=True):
            adapter = get_llm_adapter("openai")
            assert isinstance(adapter, OpenAIAdapter)
    
    def test_get_llm_adapter_specific_openai_unavailable(self):
        """Test getting specific OpenAI adapter when unavailable."""
        with patch.object(OpenAIAdapter, 'is_available', return_value=False):
            with pytest.raises(LLMError, match="OpenAI adapter requested but not configured"):
                get_llm_adapter("openai")
    
    def test_get_llm_adapter_unknown_provider(self):
        """Test getting unknown provider."""
        with pytest.raises(LLMError, match="Unknown LLM provider"):
            get_llm_adapter("unknown_provider")
    
    @patch.dict(os.environ, {"LLM_PROVIDER": "claude"})
    def test_get_llm_adapter_env_preference(self):
        """Test getting adapter with environment preference."""
        with patch.object(ClaudeAdapter, 'is_available', return_value=True):
            adapter = get_llm_adapter()
            assert isinstance(adapter, ClaudeAdapter)
    
    @patch.dict(os.environ, {"LLM_PROVIDER": "unavailable_provider"})
    def test_get_llm_adapter_env_preference_fallback(self):
        """Test fallback when environment preference is unavailable."""
        # Mock all adapters as unavailable except stub
        with patch.object(ClaudeAdapter, 'is_available', return_value=False):
            with patch.object(OpenAIAdapter, 'is_available', return_value=False):
                with patch.object(OllamaAdapter, 'is_available', return_value=False):
                    adapter = get_llm_adapter()
                    assert isinstance(adapter, StubLLMAdapter)
    
    def test_get_llm_adapter_auto_detect_order(self):
        """Test auto-detection order preference."""
        # Make Claude available first
        with patch.object(ClaudeAdapter, 'is_available', return_value=True):
            with patch.object(OpenAIAdapter, 'is_available', return_value=True):
                with patch.object(OllamaAdapter, 'is_available', return_value=True):
                    adapter = get_llm_adapter()
                    # Should prefer Claude (first in order)
                    assert isinstance(adapter, ClaudeAdapter)


class TestLLMAdapterTesting:
    """Test LLM adapter testing functionality."""
    
    def test_test_llm_adapter_success(self):
        """Test successful adapter testing."""
        mock_adapter = Mock()
        mock_adapter.is_available.return_value = True
        mock_adapter.generate.return_value = "OK"
        
        result = test_llm_adapter(mock_adapter)
        assert result is True
        mock_adapter.generate.assert_called_once()
    
    def test_test_llm_adapter_not_available(self):
        """Test adapter testing when not available."""
        mock_adapter = Mock()
        mock_adapter.is_available.return_value = False
        
        result = test_llm_adapter(mock_adapter)
        assert result is False
        mock_adapter.generate.assert_not_called()
    
    def test_test_llm_adapter_generation_error(self):
        """Test adapter testing when generation fails."""
        mock_adapter = Mock()
        mock_adapter.is_available.return_value = True
        mock_adapter.generate.side_effect = Exception("Generation failed")
        
        result = test_llm_adapter(mock_adapter)
        assert result is False
    
    def test_test_llm_adapter_empty_response(self):
        """Test adapter testing with empty response."""
        mock_adapter = Mock()
        mock_adapter.is_available.return_value = True
        mock_adapter.generate.return_value = ""
        
        result = test_llm_adapter(mock_adapter)
        assert result is False


class TestEnvironmentVariables:
    """Test environment variable handling."""
    
    @patch.dict(os.environ, {}, clear=True)
    def test_adapters_without_env_vars(self):
        """Test adapter behavior without environment variables."""
        openai_adapter = OpenAIAdapter()
        assert openai_adapter.is_available() is False
        
        claude_adapter = ClaudeAdapter()
        assert claude_adapter.is_available() is False
        
        ollama_adapter = OllamaAdapter()
        assert ollama_adapter.base_url == "http://localhost:11434"
        assert ollama_adapter.model == "llama2"
    
    @patch.dict(os.environ, {
        "OPENAI_API_KEY": "test-openai-key",
        "ANTHROPIC_API_KEY": "test-claude-key",
        "OLLAMA_BASE_URL": "http://custom-ollama:8080",
        "OLLAMA_MODEL": "custom-model"
    })
    def test_adapters_with_env_vars(self):
        """Test adapter behavior with environment variables."""
        openai_adapter = OpenAIAdapter()
        assert openai_adapter.api_key == "test-openai-key"
        assert openai_adapter.is_available() is True
        
        claude_adapter = ClaudeAdapter()
        assert claude_adapter.api_key == "test-claude-key"
        assert claude_adapter.is_available() is True
        
        ollama_adapter = OllamaAdapter()
        assert ollama_adapter.base_url == "http://custom-ollama:8080"
        assert ollama_adapter.model == "custom-model"


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_adapter_initialization_with_none_values(self):
        """Test adapter initialization with None values."""
        openai_adapter = OpenAIAdapter(api_key=None, model=None)
        assert openai_adapter.api_key is None
        assert openai_adapter.model is None  # Should handle None gracefully
        
        claude_adapter = ClaudeAdapter(api_key=None, model=None)
        assert claude_adapter.api_key is None
        assert claude_adapter.model is None
    
    def test_multiple_adapter_instances(self):
        """Test that multiple adapter instances work independently."""
        adapter1 = OpenAIAdapter(api_key="key1")
        adapter2 = OpenAIAdapter(api_key="key2")
        
        assert adapter1.api_key != adapter2.api_key
        assert adapter1.is_available() is True
        assert adapter2.is_available() is True