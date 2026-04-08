"""PostgreSQL conversation store for enterprise scale"""
import asyncpg
import json
import logging
from typing import Dict, List, Optional
from datetime import datetime, timezone
from exceptions import DatabaseError
from config import settings

logger = logging.getLogger(__name__)
 
class PostgreSQLConversationStore:
    """PostgreSQL-based conversation storage for enterprise scale"""
    
    def __init__(self, tenant_id: str = "default"):
        self.tenant_id = tenant_id
        self.pool = None
        
    async def initialize(self):
        """Initialize connection pool"""
        try:
            if settings.postgres_url:
                self.pool = await asyncpg.create_pool(settings.postgres_url)
            else:
                self.pool = await asyncpg.create_pool(
                    host=settings.postgres_host,
                    port=settings.postgres_port,
                    database=settings.postgres_db,
                    user=settings.postgres_user,
                    password=settings.postgres_password
                )
            
            await self._create_tables()
            logger.info(f"PostgreSQL store initialized for tenant {self.tenant_id}")
            
        except Exception as e:
            logger.error(f"Failed to initialize PostgreSQL: {e}")
            raise DatabaseError(f"Database initialization failed: {str(e)}")
    
    async def _create_tables(self):
        """Create tables if they don't exist"""
        async with self.pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id SERIAL PRIMARY KEY,
                    tenant_id VARCHAR(100) NOT NULL,
                    conversation_id VARCHAR(200) NOT NULL,
                    turn_number INTEGER NOT NULL,
                    email_content TEXT NOT NULL,
                    agent_reply TEXT NOT NULL,
                    system_prompt TEXT,
                    extracted_data JSONB,
                    metadata JSONB,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                    UNIQUE(tenant_id, conversation_id, turn_number)
                );
                
                CREATE INDEX IF NOT EXISTS idx_conversations_tenant_conv 
                ON conversations(tenant_id, conversation_id);
                
                CREATE INDEX IF NOT EXISTS idx_conversations_created 
                ON conversations(created_at);
            """)
    
    async def save_conversation_turn(
        self,
        conversation_id: str,
        turn_number: int,
        email_content: str,
        agent_reply: str,
        system_prompt: Optional[str] = None,
        extracted_data: Optional[Dict] = None,
        metadata: Optional[Dict] = None
    ):
        """Save a conversation turn"""
        try:
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO conversations 
                    (tenant_id, conversation_id, turn_number, email_content, 
                     agent_reply, system_prompt, extracted_data, metadata)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    ON CONFLICT (tenant_id, conversation_id, turn_number)
                    DO UPDATE SET
                        email_content = EXCLUDED.email_content,
                        agent_reply = EXCLUDED.agent_reply,
                        system_prompt = EXCLUDED.system_prompt,
                        extracted_data = EXCLUDED.extracted_data,
                        metadata = EXCLUDED.metadata,
                        created_at = NOW()
                """, self.tenant_id, conversation_id, turn_number, email_content,
                    agent_reply, system_prompt, json.dumps(extracted_data or {}),
                    json.dumps(metadata or {}))
                
                logger.debug(f"Saved turn {turn_number} for {conversation_id}")
                
        except Exception as e:
            logger.error(f"Failed to save conversation turn: {e}")
            raise DatabaseError(f"Failed to save conversation: {str(e)}")
    
    async def get_conversation_history(self, conversation_id: str) -> List[Dict]:
        """Get full conversation history"""
        try:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT turn_number, email_content, agent_reply, system_prompt,
                           extracted_data, metadata, created_at
                    FROM conversations
                    WHERE tenant_id = $1 AND conversation_id = $2
                    ORDER BY turn_number
                """, self.tenant_id, conversation_id)
                
                history = []
                for row in rows:
                    turn_data = {
                        "turn_number": row["turn_number"],
                        "email_content": row["email_content"],
                        "agent_reply": row["agent_reply"],
                        "system_prompt": row["system_prompt"],
                        "extracted_data": row["extracted_data"],
                        "timestamp": row["created_at"].isoformat(),
                        "metadata": row["metadata"]
                    }
                    history.append(turn_data)
                
                return history
                
        except Exception as e:
            logger.error(f"Failed to get conversation history: {e}")
            raise DatabaseError(f"Failed to retrieve conversation: {str(e)}")
    
    async def get_latest_turn(self, conversation_id: str) -> Optional[Dict]:
        """Get the most recent turn"""
        try:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow("""
                    SELECT turn_number, email_content, agent_reply, system_prompt,
                           extracted_data, metadata, created_at
                    FROM conversations
                    WHERE tenant_id = $1 AND conversation_id = $2
                    ORDER BY turn_number DESC
                    LIMIT 1
                """, self.tenant_id, conversation_id)
                
                if not row:
                    return None
                
                return {
                    "turn_number": row["turn_number"],
                    "email_content": row["email_content"],
                    "agent_reply": row["agent_reply"],
                    "system_prompt": row["system_prompt"],
                    "extracted_data": row["extracted_data"],
                    "timestamp": row["created_at"].isoformat(),
                    "metadata": row["metadata"]
                }
                
        except Exception as e:
            logger.error(f"Failed to get latest turn for conversation: {e}")
            return None
    
    async def list_conversations(self, limit: int = 100) -> List[str]:
        """List conversation IDs for this tenant"""
        try:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT DISTINCT conversation_id
                    FROM conversations
                    WHERE tenant_id = $1
                    ORDER BY conversation_id
                    LIMIT $2
                """, self.tenant_id, limit)
                
                return [row["conversation_id"] for row in rows]
                
        except Exception as e:
            logger.error(f"Failed to list conversations: {e}")
            return []
    
    async def delete_conversation(self, conversation_id: str):
        """Delete entire conversation"""
        try:
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    DELETE FROM conversations
                    WHERE tenant_id = $1 AND conversation_id = $2
                """, self.tenant_id, conversation_id)
                
                logger.info(f"Deleted conversation {conversation_id}")
                
        except Exception as e:
            logger.error(f"Failed to delete conversation: {e}")
            raise DatabaseError(f"Failed to delete conversation: {str(e)}")
    
    async def get_conversation_summary(self, conversation_id: str) -> Dict:
        """Get conversation summary"""
        try:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow("""
                    SELECT 
                        COUNT(*) as total_turns,
                        MIN(created_at) as first_turn,
                        MAX(created_at) as last_turn,
                        (SELECT metadata->>'agent_name' FROM conversations 
                         WHERE tenant_id = $1 AND conversation_id = $2 
                         ORDER BY turn_number LIMIT 1) as agent_name,
                        (SELECT metadata->>'next_step' FROM conversations 
                         WHERE tenant_id = $1 AND conversation_id = $2 
                         ORDER BY turn_number DESC LIMIT 1) as final_status,
                        (SELECT extracted_data FROM conversations 
                         WHERE tenant_id = $1 AND conversation_id = $2 
                         ORDER BY turn_number DESC LIMIT 1) as extracted_data
                    FROM conversations
                    WHERE tenant_id = $1 AND conversation_id = $2
                """, self.tenant_id, conversation_id)
                
                if not row or row["total_turns"] == 0:
                    return {}
                
                return {
                    "conversation_id": conversation_id,
                    "total_turns": row["total_turns"],
                    "first_turn_timestamp": row["first_turn"].isoformat(),
                    "last_turn_timestamp": row["last_turn"].isoformat(),
                    "agent_name": row["agent_name"],
                    "final_status": row["final_status"],
                    "extracted_data": json.dumps(row["extracted_data"]) if row["extracted_data"] else "{}"
                }
                
        except Exception as e:
            logger.error(f"Failed to get conversation summary: {e}")
            return {}
    
    async def close(self):
        """Close connection pool"""
        if self.pool:
            await self.pool.close()