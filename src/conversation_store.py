import chromadb
from typing import Dict, List, Optional
import json
from datetime import datetime, timezone
import logging
from exceptions import DatabaseError
 
logger = logging.getLogger(__name__)

class ConversationStore:
    """ChromaDB-based conversation storage for production use"""
    _clients = {}  # Shared client instances per persist directory
    
    def __init__(self, persist_directory: str = "./chroma_db", tenant_id: str = "default"):
        try:
            # Reuse existing client for the same persist directory
            if persist_directory not in ConversationStore._clients:
                ConversationStore._clients[persist_directory] = chromadb.PersistentClient(
                    path=persist_directory
                )
            
            self.client = ConversationStore._clients[persist_directory]
            
            # Create tenant-specific collection
            collection_name = f"conversations_{tenant_id}"
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"description": f"Email conversations for tenant {tenant_id}"}
            )
            logger.info(f"Initialized conversation store for tenant {tenant_id}")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise DatabaseError(f"Database initialization failed: {str(e)}")
    
    def save_conversation_turn(
        self,
        conversation_id: str,
        turn_number: int,
        email_content: str,
        agent_reply: str,
        system_prompt: Optional[str] = None,
        extracted_data: Optional[Dict] = None,
        metadata: Optional[Dict] = None
    ):
        """Save a single conversation turn with full context"""
        doc_id = f"{conversation_id}_turn_{turn_number}"
        
        try:
            document = {
                "email_content": email_content,
                "agent_reply": agent_reply,
                "system_prompt": system_prompt or "",
                "extracted_data": json.dumps(extracted_data or {}),
                "timestamp": datetime.now(tz=timezone.utc).isoformat()
            }
        except (TypeError, ValueError) as e:
            logger.error(f"JSON serialization failed: {e}")
            raise DatabaseError(f"Failed to serialize conversation data: {str(e)}")
        
        meta = {
            "conversation_id": conversation_id,
            "turn_number": turn_number,
            **(metadata or {})
        }
        
        try:
            self.collection.upsert(
                ids=[doc_id],
                documents=[json.dumps(document)],
                metadatas=[meta]
            )
            logger.debug(f"Saved conversation turn {turn_number} for {conversation_id}")
        except Exception as e:
            logger.error(f"Failed to save conversation turn: {e}")
            raise DatabaseError(f"Failed to save conversation: {str(e)}")
    
    def get_conversation_history(self, conversation_id: str) -> List[Dict]:
        """Retrieve full conversation history with all context"""
        try:
            results = self.collection.get(
                where={"conversation_id": conversation_id}
            )
        except Exception as e:
            logger.error(f"Failed to retrieve conversation history: {e}")
            raise DatabaseError(f"Failed to retrieve conversation: {str(e)}")
        
        if not results["ids"]:
            return []
        
        history = []
        for doc, meta in zip(results["documents"], results["metadatas"]):
            try:
                turn_data = json.loads(doc)
                turn_data["turn_number"] = meta.get("turn_number", 0)
                turn_data["metadata"] = meta
                history.append(turn_data)
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Skipping corrupted conversation turn: {e}")
                continue
        
        # Sort by turn number
        history.sort(key=lambda x: x["turn_number"])
        return history
    
    def get_latest_turn(self, conversation_id: str) -> Optional[Dict]:
        """Get the most recent turn in a conversation"""
        try:
            history = self.get_conversation_history(conversation_id)
            return history[-1] if history else None
        except Exception as e:
            logger.error(f"Failed to get latest turn for {conversation_id}: {e}")
            return None
    
    def delete_conversation(self, conversation_id: str):
        """Delete entire conversation"""
        try:
            results = self.collection.get(
                where={"conversation_id": conversation_id}
            )
            
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.info(f"Deleted conversation {conversation_id}")
        except Exception as e:
            logger.error(f"Failed to delete conversation {conversation_id}: {e}")
            raise DatabaseError(f"Failed to delete conversation: {str(e)}")
    
    def list_conversations(self, limit: int = 100) -> List[str]:
        """List all conversation IDs"""
        results = self.collection.get(limit=limit)
        
        if not results["metadatas"]:
            return []
        
        conv_ids = set(meta["conversation_id"] for meta in results["metadatas"])
        return sorted(list(conv_ids))
    
    def get_conversation_summary(self, conversation_id: str) -> Dict:
        """Get conversation summary with metadata"""
        history = self.get_conversation_history(conversation_id)
        
        if not history:
            return {}
        
        results = self.collection.get(
            where={"conversation_id": conversation_id}
        )
        
        return {
            "conversation_id": conversation_id,
            "total_turns": len(history),
            "first_turn_timestamp": history[0].get("timestamp"),
            "last_turn_timestamp": history[-1].get("timestamp"),
            "agent_name": results["metadatas"][0].get("agent_name") if results["metadatas"] else None,
            "final_status": results["metadatas"][-1].get("next_step") if results["metadatas"] else None,
            "extracted_data": history[-1].get("extracted_data")
        }
