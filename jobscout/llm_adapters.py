"""LLM adapter interface for different providers."""

import logging
import os
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


class LLMAdapter(ABC):
    """Abstract base class for LLM adapters."""
    
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text from prompt.
        
        Args:
            prompt: Input prompt text
            
        Returns:
            Generated text response
            
        Raises:
            LLMError: On generation failures
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the LLM provider is available and configured.
        
        Returns:
            True if provider is ready for use
        """
        pass


class LLMError(Exception):
    """LLM generation error."""


class StubLLMAdapter(LLMAdapter):
    """Stub LLM adapter for testing and development."""
    
    def generate(self, prompt: str) -> str:
        """Generate a stub response."""
        return """Dear Hiring Manager,

I am writing to express my strong interest in this position. Based on the job requirements, I believe my background and skills make me an excellent candidate.

In my previous roles, I have developed expertise in the key technologies and methodologies mentioned in your job posting. I am particularly excited about the opportunity to contribute to your team's goals and help drive the company's success.

I would welcome the opportunity to discuss how my experience and passion for technology can benefit your organization. Thank you for considering my application.

Best regards,
[Your Name]

---
[This is a generated cover letter template. Please customize before sending.]"""
    
    def is_available(self) -> bool:
        """Stub is always available."""
        return True


class OpenAIAdapter(LLMAdapter):
    """OpenAI GPT adapter."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self._client = None
    
    def _get_client(self):
        """Lazy load OpenAI client."""
        if self._client is None:
            try:
                import openai
                self._client = openai.OpenAI(api_key=self.api_key)
            except ImportError:
                raise LLMError("OpenAI package not installed. Run: pip install openai")
            except Exception as e:
                raise LLMError(f"Failed to initialize OpenAI client: {e}")
        return self._client
    
    def generate(self, prompt: str) -> str:
        """Generate text using OpenAI API."""
        if not self.is_available():
            raise LLMError("OpenAI API key not configured")
        
        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            raise LLMError(f"OpenAI generation failed: {e}")
    
    def is_available(self) -> bool:
        """Check if OpenAI is configured."""
        return bool(self.api_key)


class ClaudeAdapter(LLMAdapter):
    """Anthropic Claude adapter."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307"):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model
        self._client = None
    
    def _get_client(self):
        """Lazy load Claude client."""
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                raise LLMError("Anthropic package not installed. Run: pip install anthropic")
            except Exception as e:
                raise LLMError(f"Failed to initialize Claude client: {e}")
        return self._client
    
    def generate(self, prompt: str) -> str:
        """Generate text using Claude API."""
        if not self.is_available():
            raise LLMError("Claude API key not configured")
        
        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.model,
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}]
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Claude generation failed: {e}")
            raise LLMError(f"Claude generation failed: {e}")
    
    def is_available(self) -> bool:
        """Check if Claude is configured."""
        return bool(self.api_key)


class OllamaAdapter(LLMAdapter):
    """Ollama local LLM adapter."""
    
    def __init__(self, base_url: Optional[str] = None, model: str = "llama2"):
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama2")
    
    def generate(self, prompt: str) -> str:
        """Generate text using Ollama API."""
        if not self.is_available():
            raise LLMError("Ollama not available")
        
        try:
            import requests
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=60
            )
            response.raise_for_status()
            
            data = response.json()
            return data.get("response", "").strip()
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama request failed: {e}")
            raise LLMError(f"Ollama request failed: {e}")
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            raise LLMError(f"Ollama generation failed: {e}")
    
    def is_available(self) -> bool:
        """Check if Ollama is available."""
        try:
            import requests
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False


def get_llm_adapter(provider: Optional[str] = None) -> LLMAdapter:
    """Get LLM adapter based on environment configuration.
    
    Args:
        provider: Specific provider to use ("openai", "claude", "ollama", "stub")
                 If None, auto-detect from environment
                 
    Returns:
        Configured LLM adapter
        
    Raises:
        LLMError: If no suitable provider is available
    """
    
    # Check if LLM generation is disabled
    if os.getenv("DISABLE_LLM_GENERATION", "false").lower() == "true":
        logger.info("LLM generation disabled by environment variable")
        return StubLLMAdapter()
    
    # Use specific provider if requested
    if provider:
        if provider == "stub":
            return StubLLMAdapter()
        elif provider == "openai":
            adapter = OpenAIAdapter()
            if adapter.is_available():
                return adapter
            raise LLMError("OpenAI adapter requested but not configured")
        elif provider == "claude":
            adapter = ClaudeAdapter()
            if adapter.is_available():
                return adapter
            raise LLMError("Claude adapter requested but not configured")
        elif provider == "ollama":
            adapter = OllamaAdapter()
            if adapter.is_available():
                return adapter
            raise LLMError("Ollama adapter requested but not available")
        else:
            raise LLMError(f"Unknown LLM provider: {provider}")
    
    # Auto-detect from environment
    provider_preference = os.getenv("LLM_PROVIDER", "").lower()
    
    if provider_preference:
        # Try specific provider from env
        try:
            return get_llm_adapter(provider_preference)
        except LLMError:
            logger.warning(f"Preferred provider {provider_preference} not available, falling back")
    
    # Try providers in order of preference
    providers_to_try = [
        ("claude", ClaudeAdapter),
        ("openai", OpenAIAdapter), 
        ("ollama", OllamaAdapter),
    ]
    
    for name, adapter_class in providers_to_try:
        try:
            adapter = adapter_class()
            if adapter.is_available():
                logger.info(f"Using {name} LLM adapter")
                return adapter
        except Exception as e:
            logger.debug(f"Failed to initialize {name} adapter: {e}")
            continue
    
    # Fall back to stub
    logger.warning("No LLM providers available, using stub adapter")
    return StubLLMAdapter()


def test_llm_adapter(adapter: LLMAdapter) -> bool:
    """Test if an LLM adapter is working.
    
    Args:
        adapter: LLM adapter to test
        
    Returns:
        True if adapter responds successfully
    """
    
    try:
        if not adapter.is_available():
            return False
        
        response = adapter.generate("Hello, please respond with 'OK'")
        return len(response.strip()) > 0
        
    except Exception as e:
        logger.error(f"LLM adapter test failed: {e}")
        return False