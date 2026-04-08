"""Production configuration management"""
from pydantic_settings import BaseSettings
from typing import Optional
import os
 
class Settings(BaseSettings):
    # LLM Configuration
    bedrock_model_id: str = "anthropic.claude-3-haiku-20240307-v1:0"
    bedrock_region: str = "us-east-1"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 4000
    
    # Security
    api_key: Optional[str] = None
    max_email_length: int = 10000
    max_conversation_turns: int = 50
    
    def __init__(self, **kwargs):
        try:
            super().__init__(**kwargs)
            self._validate_config()
        except (ValueError, TypeError) as e:
            raise ValueError(f"Configuration validation failed: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Unexpected configuration error: {str(e)}")
    
    def _validate_config(self):
        """Validate configuration values"""
        if self.max_email_length <= 0:
            raise ValueError("max_email_length must be positive")
        if self.max_conversation_turns <= 0:
            raise ValueError("max_conversation_turns must be positive")
        if self.llm_temperature < 0 or self.llm_temperature > 2:
            raise ValueError("llm_temperature must be between 0 and 2")
        if self.postgres_port <= 0 or self.postgres_port > 65535:
            raise ValueError("postgres_port must be between 1 and 65535")
        if self.redis_port <= 0 or self.redis_port > 65535:
            raise ValueError("redis_port must be between 1 and 65535")
    
    # Database
    chroma_persist_directory: str = "./chroma_db"
    
    # PostgreSQL Configuration
    postgres_url: Optional[str] = None
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "email_agent"
    postgres_user: str = "postgres"
    postgres_password: Optional[str] = None
    
    # Redis Configuration
    redis_url: Optional[str] = None
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    cache_ttl: int = 3600  # 1 hour
    
    # Storage Backend
    storage_backend: str = "chromadb"  # "chromadb" or "postgresql"
    enable_redis_cache: bool = False
    
    # Rate Limiting
    rate_limit_requests: int = 100
    rate_limit_window: int = 3600  # 1 hour
    
    # Logging
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"

try:
    settings = Settings()
except (ValueError, TypeError) as e:
    import logging
    logging.error(f"Configuration validation error: {e}")
    raise RuntimeError(f"Configuration validation failed: {str(e)}")
except Exception as e:
    import logging
    logging.error(f"Failed to initialize settings: {e}")
    raise RuntimeError(f"Configuration initialization failed: {str(e)}")