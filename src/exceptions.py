"""Custom exceptions for production error handling"""

class EmailAgentError(Exception):
    """Base exception for email agent errors"""
    pass

class ValidationError(EmailAgentError):
    """Input validation errors"""
    pass

class SecurityError(EmailAgentError):
    """Security-related errors"""
    pass

class DatabaseError(EmailAgentError):
    """Database operation errors"""
    pass

class LLMError(EmailAgentError):
    """LLM service errors"""
    pass

class ConversationError(EmailAgentError):
    """Conversation processing errors"""
    pass