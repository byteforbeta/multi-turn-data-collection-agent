"""Security utilities for production"""
import re
from typing import Optional

class InputSanitizer:
    """Sanitize user inputs to prevent injection attacks"""
    
    # Patterns that might indicate prompt injection
    SUSPICIOUS_PATTERNS = [
        r"ignore\s+(previous|above|all)\s+instructions",
        r"system\s*:\s*you\s+are",
        r"<\|im_start\|>",
        r"<\|im_end\|>",
        r"\[INST\]",
        r"\[/INST\]",
    ]
     
    @staticmethod
    def sanitize_email_content(content: str, max_length: int = 10000) -> str:
        """Sanitize email content"""
        if not content:
            raise ValueError("Email content cannot be empty")
        
        # Limit length
        if len(content) > max_length:
            raise ValueError(f"Email content exceeds maximum length of {max_length}")
        
        # Check for suspicious patterns
        content_lower = content.lower()
        for pattern in InputSanitizer.SUSPICIOUS_PATTERNS:
            try:
                if re.search(pattern, content_lower, re.IGNORECASE):
                    raise ValueError("Email content contains suspicious patterns")
            except re.error:
                # Skip invalid regex patterns
                continue
        
        return content.strip()
    
    @staticmethod
    def sanitize_system_prompt(prompt: str, max_length: int = 5000) -> str:
        """Sanitize system prompt"""
        if not prompt:
            raise ValueError("System prompt cannot be empty")
        
        if len(prompt) > max_length:
            raise ValueError(f"System prompt exceeds maximum length of {max_length}")
        
        return prompt.strip()
    
    @staticmethod
    def sanitize_conversation_id(conv_id: str) -> str:
        """Sanitize conversation ID"""
        if not conv_id:
            raise ValueError("Conversation ID cannot be empty")
        
        # Only allow alphanumeric, hyphens, and underscores
        try:
            if not re.match(r'^[a-zA-Z0-9_-]+$', conv_id):
                raise ValueError("Invalid conversation ID format")
        except re.error:
            raise ValueError("Invalid conversation ID format")
        
        if len(conv_id) > 100:
            raise ValueError("Conversation ID too long")
        
        return conv_id
    
    @staticmethod
    def sanitize_agent_name(name: Optional[str]) -> Optional[str]:
        """Sanitize agent name"""
        if not name:
            return None
        
        if len(name) > 100:
            raise ValueError("Agent name too long")
        
        return name.strip()
