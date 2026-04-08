from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from pydantic import BaseModel
from typing import Optional, Literal
import uuid
import logging
from email_agent import EmailAgent, EmailRequest, AgentResponse
from config import settings
from auth import verify_api_key
from exceptions import ValidationError, SecurityError, DatabaseError, LLMError, ConversationError
 
# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Rate limiter
limiter = Limiter(key_func=get_remote_address)
 
app = FastAPI(
    title="Email Agent API", 
    version="1.0.0",
    description="Production-grade email processing agent with LangGraph"
)

# Add rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agent
try:
    agent = EmailAgent()
    logger.info("Email agent initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize email agent: {e}")
    raise

@app.post("/process-email", response_model=AgentResponse)
@limiter.limit(f"{settings.rate_limit_requests}/{settings.rate_limit_window}")
async def process_vendor_email(
    request_obj: Request,
    request: EmailRequest, 
    authenticated: bool = Depends(verify_api_key)
):
    """Process vendor email responses using LangGraph workflow"""
    try:
        # Sanitize conversation_id for logging to prevent log injection
        safe_conv_id = request.conversation_id.replace('\n', '').replace('\r', '') if request.conversation_id else 'None'
        logger.info(f"Processing email request for conversation: {safe_conv_id}")
        
        # Generate conversation_id if not provided
        if not request.conversation_id:
            request.conversation_id = str(uuid.uuid4())
        
        # Process email through LangGraph
        response = await agent.process_email(request)
        
        logger.info(f"Email processed successfully: {safe_conv_id}, status: {response.next_step}")
        return response
    
    except ValidationError as e:
        logger.warning(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail="Invalid input data")
    
    except SecurityError as e:
        logger.warning(f"Security error: {e}")
        raise HTTPException(status_code=400, detail="Security validation failed")
    
    except ConversationError as e:
        logger.error(f"Conversation error: {e}")
        raise HTTPException(status_code=422, detail="Unable to process conversation")
    
    except DatabaseError as e:
        logger.error(f"Database error: {e}")
        raise HTTPException(status_code=503, detail="Service temporarily unavailable")
    
    except LLMError as e:
        logger.error(f"LLM error: {e}")
        raise HTTPException(status_code=503, detail="AI service temporarily unavailable")
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/health")
async def health_check():
    """Comprehensive health check"""
    try:
        # Test database connection
        await agent._ensure_store()
        conversations = agent.store.list_conversations(limit=1)
        
        # Test LLM connection (simple test)
        from langchain_core.messages import HumanMessage
        test_response = agent.llm.invoke([HumanMessage(content="test")])
        
        return {
            "status": "healthy",
            "database": "connected",
            "llm": "connected",
            "version": "1.0.0"
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unhealthy")

@app.get("/metrics")
async def get_metrics(authenticated: bool = Depends(verify_api_key)):
    """Basic metrics endpoint"""
    try:
        await agent._ensure_store()
        conversations = agent.store.list_conversations(limit=1000)
        return {
            "total_conversations": len(conversations),
            "status": "operational"
        }
    except Exception as e:
        logger.error(f"Metrics collection failed: {e}")
        raise HTTPException(status_code=500, detail="Metrics unavailable")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level=settings.log_level.lower())