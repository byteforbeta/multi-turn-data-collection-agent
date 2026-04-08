"""Redis caching for performance optimization"""
try:
    import redis.asyncio as redis
except ImportError:
    redis = None
import json
import logging
from typing import Optional, Dict, Any
from config import settings

logger = logging.getLogger(__name__)
 
class RedisCache:
    """Redis-based caching for conversation data and LLM responses"""
    
    def __init__(self):
        self.redis_client = None
        
    async def initialize(self):
        """Initialize Redis connection"""
        if redis is None:
            logger.warning("Redis not available, caching disabled")
            return
            
        try:
            if settings.redis_url:
                self.redis_client = redis.from_url(settings.redis_url)
            else:
                self.redis_client = redis.Redis(
                    host=settings.redis_host,
                    port=settings.redis_port,
                    db=settings.redis_db,
                    password=settings.redis_password,
                    decode_responses=True
                )
            
            # Test connection
            await self.redis_client.ping()
            logger.info("Redis cache initialized successfully")
            
        except Exception as e:
            logger.warning(f"Redis initialization failed: {e}")
            self.redis_client = None
    
    async def get_conversation_cache(self, tenant_id: str, conversation_id: str) -> Optional[Dict]:
        """Get cached conversation data"""
        if not self.redis_client:
            return None
            
        try:
            key = f"conv:{tenant_id}:{conversation_id}"
            data = await self.redis_client.get(key)
            
            if data:
                logger.debug(f"Cache hit for conversation {conversation_id}")
                return json.loads(data)
            
            return None
            
        except Exception as e:
            logger.warning(f"Cache get failed: {e}")
            return None
    
    async def set_conversation_cache(self, tenant_id: str, conversation_id: str, data: Dict):
        """Cache conversation data"""
        if not self.redis_client:
            return
            
        try:
            key = f"conv:{tenant_id}:{conversation_id}"
            await self.redis_client.setex(
                key, 
                settings.cache_ttl, 
                json.dumps(data, default=str)
            )
            
            logger.debug(f"Cached conversation {conversation_id}")
            
        except Exception as e:
            logger.warning(f"Cache set failed: {e}")
    
    async def get_llm_response_cache(self, prompt_hash: str) -> Optional[str]:
        """Get cached LLM response"""
        if not self.redis_client:
            return None
            
        try:
            key = f"llm:{prompt_hash}"
            response = await self.redis_client.get(key)
            
            if response:
                logger.debug(f"LLM cache hit for {prompt_hash[:8]}...")
                return response
            
            return None
            
        except Exception as e:
            logger.warning(f"LLM cache get failed: {e}")
            return None
    
    async def set_llm_response_cache(self, prompt_hash: str, response: str):
        """Cache LLM response"""
        if not self.redis_client:
            return
            
        try:
            key = f"llm:{prompt_hash}"
            # Cache LLM responses for longer (6 hours)
            await self.redis_client.setex(key, settings.cache_ttl * 6, response)
            
            logger.debug(f"Cached LLM response {prompt_hash[:8]}...")
            
        except Exception as e:
            logger.warning(f"LLM cache set failed: {e}")
    
    async def invalidate_conversation(self, tenant_id: str, conversation_id: str):
        """Remove conversation from cache"""
        if not self.redis_client:
            return
            
        try:
            key = f"conv:{tenant_id}:{conversation_id}"
            await self.redis_client.delete(key)
            
            logger.debug(f"Invalidated cache for {conversation_id}")
            
        except Exception as e:
            logger.warning(f"Cache invalidation failed: {e}")
    
    async def get_rate_limit_count(self, identifier: str) -> int:
        """Get current rate limit count"""
        if not self.redis_client:
            return 0
            
        try:
            key = f"rate:{identifier}"
            count = await self.redis_client.get(key)
            return int(count) if count else 0
            
        except Exception as e:
            logger.warning(f"Rate limit get failed: {e}")
            return 0
    
    async def increment_rate_limit(self, identifier: str) -> int:
        """Increment rate limit counter"""
        if not self.redis_client:
            return 1
            
        try:
            key = f"rate:{identifier}"
            pipe = self.redis_client.pipeline()
            pipe.incr(key)
            pipe.expire(key, settings.rate_limit_window)
            results = await pipe.execute()
            
            return results[0]
            
        except Exception as e:
            logger.warning(f"Rate limit increment failed: {e}")
            return 1
    
    async def close(self):
        """Close Redis connection"""
        if self.redis_client:
            await self.redis_client.close()

# Global cache instance
cache = RedisCache()