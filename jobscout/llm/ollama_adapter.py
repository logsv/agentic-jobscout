"""Ollama adapter for local LLM inference."""

import os
import json
import logging
from typing import Dict, List, Optional
import requests

logger = logging.getLogger(__name__)


def _get_base_url() -> str:
    """Get Ollama base URL from config or environment."""
    try:
        from ..config import get_config
        return get_config().ollama.base_url
    except ImportError:
        # Fallback to environment variable
        return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


class OllamaError(Exception):
    """Ollama API error."""
    pass


def ollama_generate(prompt: str, model: str, temperature: float = 0.4, json_mode: bool = False) -> str:
    """Generate text using Ollama's /api/generate endpoint.
    
    Args:
        prompt: Input prompt text
        model: Model name (e.g., "qwen2.5:3b-instruct")
        temperature: Sampling temperature (0.0-1.0)
        json_mode: If True, requests JSON format output
        
    Returns:
        Generated text response
        
    Raises:
        OllamaError: On API errors or connection failures
    """
    url = f"{_get_base_url()}/api/generate"
    
    payload = {
        "model": model,
        "prompt": prompt,
        "options": {"temperature": temperature},
        "stream": False,
    }
    
    if json_mode:
        payload["format"] = "json"
    
    try:
        logger.debug(f"Ollama generate request to {url} with model {model}")
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        
        data = response.json()
        result = data.get("response", "")
        
        if not result:
            raise OllamaError("Empty response from Ollama")
        
        logger.debug(f"Ollama generate success: {len(result)} characters")
        return result
        
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(f"Failed to connect to Ollama at {_get_base_url()}: {e}")
    except requests.exceptions.Timeout as e:
        raise OllamaError(f"Ollama request timed out: {e}")
    except requests.exceptions.HTTPError as e:
        raise OllamaError(f"Ollama HTTP error: {e}")
    except json.JSONDecodeError as e:
        raise OllamaError(f"Invalid JSON response from Ollama: {e}")
    except Exception as e:
        raise OllamaError(f"Unexpected error calling Ollama: {e}")


def ollama_chat(messages: List[Dict[str, str]], model: str, temperature: float = 0.4) -> str:
    """Generate text using Ollama's /api/chat endpoint.
    
    Args:
        messages: List of message dicts with "role" and "content" keys
        model: Model name (e.g., "llama3.1:8b-instruct-q4_K_M")
        temperature: Sampling temperature (0.0-1.0)
        
    Returns:
        Generated text response
        
    Raises:
        OllamaError: On API errors or connection failures
    """
    url = f"{_get_base_url()}/api/chat"
    
    payload = {
        "model": model,
        "messages": messages,
        "options": {"temperature": temperature},
        "stream": False
    }
    
    try:
        logger.debug(f"Ollama chat request to {url} with model {model}, {len(messages)} messages")
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        
        data = response.json()
        message = data.get("message", {})
        result = message.get("content", "")
        
        if not result:
            raise OllamaError("Empty response from Ollama chat")
        
        logger.debug(f"Ollama chat success: {len(result)} characters")
        return result
        
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(f"Failed to connect to Ollama at {_get_base_url()}: {e}")
    except requests.exceptions.Timeout as e:
        raise OllamaError(f"Ollama request timed out: {e}")
    except requests.exceptions.HTTPError as e:
        raise OllamaError(f"Ollama HTTP error: {e}")
    except json.JSONDecodeError as e:
        raise OllamaError(f"Invalid JSON response from Ollama: {e}")
    except Exception as e:
        raise OllamaError(f"Unexpected error calling Ollama: {e}")


def check_ollama_health() -> bool:
    """Check if Ollama server is running and accessible.
    
    Returns:
        True if Ollama is available, False otherwise
    """
    try:
        response = requests.get(f"{_get_base_url()}/api/tags", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def list_ollama_models() -> List[str]:
    """List available models in Ollama.
    
    Returns:
        List of model names
        
    Raises:
        OllamaError: On API errors
    """
    try:
        response = requests.get(f"{_get_base_url()}/api/tags", timeout=10)
        response.raise_for_status()
        
        data = response.json()
        models = data.get("models", [])
        return [model["name"] for model in models]
        
    except Exception as e:
        raise OllamaError(f"Failed to list Ollama models: {e}")