"""Configuration management for JobScout."""

import os
import logging
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class OllamaConfig:
    """Configuration for Ollama integration."""
    base_url: str = "http://localhost:11434"
    letter_model: str = "llama3.1:8b-instruct-q4_K_M"
    parser_model: str = "qwen2.5:3b-instruct"
    embedding_model: str = "all-minilm"
    use_ollama_embeddings: bool = False
    
    @classmethod
    def from_env(cls) -> "OllamaConfig":
        """Load Ollama configuration from environment variables."""
        return cls(
            base_url=os.getenv("OLLAMA_BASE_URL", cls.base_url),
            letter_model=os.getenv("LETTER_MODEL", cls.letter_model),
            parser_model=os.getenv("PARSER_MODEL", cls.parser_model),
            embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", cls.embedding_model),
            use_ollama_embeddings=os.getenv("USE_OLLAMA_EMBEDDINGS", "false").lower() == "true"
        )


@dataclass
class DatabaseConfig:
    """Configuration for database connection."""
    url: str = "sqlite:///jobscout.db"
    
    @classmethod
    def from_env(cls) -> "DatabaseConfig":
        """Load database configuration from environment variables."""
        return cls(
            url=os.getenv("DATABASE_URL", cls.url)
        )


@dataclass
class LLMConfig:
    """Configuration for LLM providers."""
    provider: str = "ollama"
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    disable_llm_generation: bool = False
    disable_cover_letters: bool = False
    
    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load LLM configuration from environment variables."""
        return cls(
            provider=os.getenv("LLM_PROVIDER", cls.provider),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            disable_llm_generation=os.getenv("DISABLE_LLM_GENERATION", "false").lower() == "true",
            disable_cover_letters=os.getenv("DISABLE_COVER_LETTERS", "false").lower() == "true"
        )


@dataclass
class IntegrationConfig:
    """Configuration for external integrations."""
    notion_token: Optional[str] = None
    notion_db_id: Optional[str] = None
    google_client_secret_path: Optional[str] = None
    google_token_path: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> "IntegrationConfig":
        """Load integration configuration from environment variables."""
        return cls(
            notion_token=os.getenv("NOTION_TOKEN"),
            notion_db_id=os.getenv("NOTION_DB_ID"),
            google_client_secret_path=os.getenv("GOOGLE_CLIENT_SECRET_PATH"),
            google_token_path=os.getenv("GOOGLE_TOKEN_PATH")
        )


@dataclass
class CacheConfig:
    """Configuration for caching."""
    cache_dir: str = ".cache"
    max_age_days: int = 30
    enabled: bool = True
    
    @classmethod
    def from_env(cls) -> "CacheConfig":
        """Load cache configuration from environment variables."""
        return cls(
            cache_dir=os.getenv("CACHE_DIR", cls.cache_dir),
            max_age_days=int(os.getenv("CACHE_MAX_AGE_DAYS", str(cls.max_age_days))),
            enabled=os.getenv("CACHE_ENABLED", "true").lower() == "true"
        )


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    @classmethod
    def from_env(cls) -> "LoggingConfig":
        """Load logging configuration from environment variables."""
        return cls(
            level=os.getenv("LOG_LEVEL", cls.level).upper(),
            format=os.getenv("LOG_FORMAT", cls.format)
        )


@dataclass
class Config:
    """Main configuration class containing all sub-configurations."""
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    integrations: IntegrationConfig = field(default_factory=IntegrationConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    @classmethod
    def from_env(cls) -> "Config":
        """Load complete configuration from environment variables."""
        return cls(
            ollama=OllamaConfig.from_env(),
            database=DatabaseConfig.from_env(),
            llm=LLMConfig.from_env(),
            integrations=IntegrationConfig.from_env(),
            cache=CacheConfig.from_env(),
            logging=LoggingConfig.from_env()
        )
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of issues."""
        issues = []
        
        # Validate Ollama models are specified if provider is ollama
        if self.llm.provider == "ollama":
            if not self.ollama.letter_model:
                issues.append("LETTER_MODEL must be specified when using Ollama")
            if not self.ollama.parser_model:
                issues.append("PARSER_MODEL must be specified when using Ollama")
        
        # Validate LLM API keys if using cloud providers
        if self.llm.provider == "openai" and not self.llm.openai_api_key:
            issues.append("OPENAI_API_KEY must be specified when using OpenAI")
        
        if self.llm.provider == "claude" and not self.llm.anthropic_api_key:
            issues.append("ANTHROPIC_API_KEY must be specified when using Claude")
        
        # Validate cache directory is writable
        try:
            cache_path = Path(self.cache.cache_dir)
            cache_path.mkdir(exist_ok=True)
        except Exception as e:
            issues.append(f"Cache directory not writable: {e}")
        
        # Validate Notion configuration if both are provided
        if bool(self.integrations.notion_token) != bool(self.integrations.notion_db_id):
            issues.append("Both NOTION_TOKEN and NOTION_DB_ID must be provided together")
        
        return issues
    
    def log_configuration(self) -> None:
        """Log current configuration (masking sensitive values)."""
        logger.info("=== JobScout Configuration ===")
        logger.info(f"LLM Provider: {self.llm.provider}")
        logger.info(f"Database URL: {self._mask_url(self.database.url)}")
        logger.info(f"Cache Directory: {self.cache.cache_dir}")
        logger.info(f"Cache Enabled: {self.cache.enabled}")
        
        if self.llm.provider == "ollama":
            logger.info(f"Ollama Base URL: {self.ollama.base_url}")
            logger.info(f"Letter Model: {self.ollama.letter_model}")
            logger.info(f"Parser Model: {self.ollama.parser_model}")
            logger.info(f"Embedding Model: {self.ollama.embedding_model}")
            logger.info(f"Use Ollama Embeddings: {self.ollama.use_ollama_embeddings}")
        
        logger.info(f"OpenAI API Key: {'***' if self.llm.openai_api_key else 'Not set'}")
        logger.info(f"Anthropic API Key: {'***' if self.llm.anthropic_api_key else 'Not set'}")
        logger.info(f"Notion Integration: {'Configured' if self.integrations.notion_token else 'Not configured'}")
        logger.info(f"Gmail Integration: {'Configured' if self.integrations.google_client_secret_path else 'Not configured'}")
        logger.info("=" * 30)
    
    @staticmethod
    def _mask_url(url: str) -> str:
        """Mask sensitive parts of URLs."""
        if "://" in url and "@" in url:
            # Database URL with credentials
            parts = url.split("@")
            if len(parts) == 2:
                scheme_and_creds = parts[0]
                if "://" in scheme_and_creds:
                    scheme = scheme_and_creds.split("://")[0]
                    return f"{scheme}://***@{parts[1]}"
        return url
    
    def get_model_display_name(self, model_type: str) -> str:
        """Get display name for a model type."""
        if model_type == "letter":
            return self.ollama.letter_model
        elif model_type == "parser":
            return self.ollama.parser_model
        elif model_type == "embedding":
            return self.ollama.embedding_model
        else:
            return "unknown"


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def reload_config() -> Config:
    """Reload configuration from environment variables."""
    global _config
    _config = Config.from_env()
    return _config


def validate_config() -> None:
    """Validate current configuration and log any issues."""
    config = get_config()
    issues = config.validate()
    
    if issues:
        logger.warning("Configuration validation issues found:")
        for issue in issues:
            logger.warning(f"  - {issue}")
    else:
        logger.info("Configuration validation passed")


def setup_logging() -> None:
    """Setup logging based on configuration."""
    config = get_config()
    
    # Convert string level to logging constant
    level_map = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }
    
    level = level_map.get(config.logging.level, logging.INFO)
    
    logging.basicConfig(
        level=level,
        format=config.logging.format,
        force=True  # Override any existing configuration
    )
    
    # Set specific logger levels to reduce noise
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)
    logging.getLogger('sentence_transformers').setLevel(logging.WARNING)