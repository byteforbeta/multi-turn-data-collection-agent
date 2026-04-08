"""Storage factory for different backends"""
import logging
from typing import Union
from config import settings
from conversation_store import ConversationStore
from redis_cache import cache

try:
    from postgres_store import PostgreSQLConversationStore
except ImportError:
    PostgreSQLConversationStore = None

logger = logging.getLogger(__name__)

class StorageFactory:
    """Factory for creating storage backends"""
    
    @staticmethod
    async def create_store(tenant_id: str = "default") -> Union[ConversationStore, PostgreSQLConversationStore]:
        """Create appropriate storage backend"""
        
        # Initialize Redis cache if enabled
        if settings.enable_redis_cache:
            await cache.initialize()
        
        if settings.storage_backend == "postgresql":
            if PostgreSQLConversationStore is None:
                logger.warning("PostgreSQL requested but asyncpg not installed, falling back to ChromaDB")
                return ConversationStore(settings.chroma_persist_directory, tenant_id)
            logger.info(f"Using PostgreSQL storage for tenant {tenant_id}")
            store = PostgreSQLConversationStore(tenant_id)
            await store.initialize()
            return store
        else:
            logger.info(f"Using ChromaDB storage for tenant {tenant_id}")
            return ConversationStore(settings.chroma_persist_directory, tenant_id)
    
    @staticmethod
    def get_cache():
        """Get Redis cache instance"""
        return cache if settings.enable_redis_cache else None