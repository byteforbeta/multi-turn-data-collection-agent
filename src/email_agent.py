from typing import TypedDict, Optional, Literal, Annotated, Dict, Any, List
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from storage_factory import StorageFactory
from redis_cache import cache
import hashlib
from langgraph.types import Command
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage, SystemMessage
import json
import re
import uuid
import logging
from config import settings
from security import InputSanitizer
from exceptions import ValidationError, LLMError, ConversationError, DatabaseError

logger = logging.getLogger(__name__)
  
# Pydantic Models for Structured Output
class ClassificationResult(BaseModel):
    response_type: Literal["affirmative", "clarification", "rejection", "unclear", "partial", "mixed", "out_of_context", "human_request"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    reasoning: str

class AttributeDefinition(BaseModel):
    name: str
    description: str
    required: bool = True

class EscalationRule(BaseModel):
    response_types: List[str] = Field(default=["rejection", "unclear", "partial", "mixed", "out_of_context", "human_request"])
    min_confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    max_turns: Optional[int] = Field(default=None, ge=1)
    keyword_definitions: Optional[Dict[str, str]] = Field(default=None)
    custom_conditions: Optional[Dict[str, Any]] = Field(default=None)

class EmailRequest(BaseModel):
    email_content: str
    system_prompt: Optional[str] = None
    conversation_id: Optional[str] = None
    agent_name: Optional[str] = None
    required_attributes: Optional[List[AttributeDefinition]] = None
    escalation_rules: Optional[EscalationRule] = None

class AgentResponse(BaseModel):
    next_step: Literal["success", "failure", "human"]
    reply: str
    extracted_data: Optional[Dict[str, Any]] = None
    conversation_id: str
    turn_number: int = 1

# LangGraph State
class VendorEmailState(TypedDict):
    email_content: str
    original_request: str
    conversation_id: Optional[str]
    agent_name: Optional[str]
    conversation_history: Optional[List[Dict[str, Any]]]
    required_attributes: Optional[List[AttributeDefinition]]
    escalation_rules: Optional[EscalationRule]
    response_type: Optional[Literal["affirmative", "clarification", "rejection", "unclear", "partial", "mixed", "out_of_context", "human_request"]]
    extracted_attributes: Optional[Dict[str, Any]]
    collected_attributes: Optional[Dict[str, Any]]
    draft_reply: Optional[str]
    internal_notes: Optional[str]
    next_step: Optional[Literal["success", "failure", "human"]]
    confidence_score: Optional[float]
    turn_number: int

class EmailAgent:
    def __init__(self, persist_directory: str = "./shared_email_db", tenant_id: str = "shared"):
        self.tenant_id = tenant_id
        self.store = None
        
        try:
            self.llm = ChatBedrock(
                model_id=settings.bedrock_model_id,
                model_kwargs={
                    "temperature": settings.llm_temperature,
                    "max_tokens": settings.llm_max_tokens
                }
            )
            self.graph = self._build_graph()
            logger.info(f"EmailAgent initialized for tenant {tenant_id}")
        except Exception as e:
            logger.error(f"Failed to initialize EmailAgent: {e}")
            raise ConversationError(f"Agent initialization failed: {str(e)}")
    
    async def _generate_unique_conversation_id(self, agent_name: str) -> str:
        """Generate unique conversation ID that doesn't exist in database"""
        await self._ensure_store()
        
        while True:
            # Generate ID with agent name prefix
            unique_id = f"{agent_name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:8]}"
            
            # Check if ID exists in database
            if hasattr(self.store, 'get_conversation_history'):
                if settings.storage_backend == "postgresql":
                    history = await self.store.get_conversation_history(unique_id)
                else:
                    history = self.store.get_conversation_history(unique_id)
            else:
                history = []
            
            # If no history found, ID is unique
            if not history:
                return unique_id
    
    async def _ensure_store(self):
        """Lazy initialization of storage backend"""
        if not self.store:
            self.store = await StorageFactory.create_store(self.tenant_id)
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(VendorEmailState)
        
        # Add nodes
        workflow.add_node("parse_email", self._parse_email)
        workflow.add_node("classify_response", self._classify_response)
        workflow.add_node("extract_data", self._extract_data)
        workflow.add_node("draft_reply", self._draft_reply)
        workflow.add_node("human_escalation", self._human_escalation)
        
        # Add edges
        workflow.add_edge(START, "parse_email")
        workflow.add_edge("parse_email", "classify_response")
        
        # Conditional routing from classify_response
        workflow.add_conditional_edges(
            "classify_response",
            self._route_after_classification,
            {
                "extract_data": "extract_data",
                "draft_reply": "draft_reply", 
                "human_escalation": "human_escalation"
            }
        )
        
        workflow.add_edge("extract_data", END)
        workflow.add_edge("draft_reply", END)
        workflow.add_edge("human_escalation", END)
        
        return workflow.compile()
    
    def _parse_email(self, state: VendorEmailState) -> VendorEmailState:
        """Extract and understand vendor response with conversation history"""
        agent_name = state.get('agent_name', 'Email Agent')
        conversation_id = state.get('conversation_id')
        
        # Get conversation history for context
        history_context = ""
        if conversation_id and self.store:
            if hasattr(self.store, 'get_conversation_history'):
                history = self.store.get_conversation_history(conversation_id)
            else:
                history = []
            if history:
                history_context = "\n\nPrevious Conversation Context:\n"
                for turn in history[-3:]:  # Last 3 turns for better context
                    email_snippet = turn.get('email_content', '')[:200]
                    reply_snippet = turn.get('agent_reply', '')[:150]
                    history_context += f"Turn {turn['turn_number']}:\n  Customer: {email_snippet}...\n  Agent: {reply_snippet}...\n\n"
        
        # Enhanced parsing with better context understanding
        prompt = f"""
        You are {agent_name}, an AI email assistant analyzing a customer email.
        {history_context}
        
        Analyze this NEW customer email:
        
        Email Content: {state['email_content']}
        Original System Request: {state['original_request']}
        
        Provide analysis covering:
        1. What is the customer responding to or asking about?
        2. Key information they provided (data, attachments, confirmations)
        3. Any references to previous emails or conversations
        4. Customer's tone and urgency level
        5. Any special requests or concerns mentioned
        6. Whether they seem confused or need clarification
        
        Focus on understanding the customer's intent and context from their perspective.
        """
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            state["internal_notes"] = response.content
        except (ConnectionError, TimeoutError) as e:
            logger.error(f"LLM connection failed in parse_email: {e}")
            state["internal_notes"] = "Error parsing email - connection issue"
        except Exception as e:
            logger.error(f"LLM invocation failed in parse_email: {e}")
            state["internal_notes"] = "Error parsing email - processing issue"
        
        return state
    
    def _classify_response(self, state: VendorEmailState) -> VendorEmailState:
        """Categorize vendor response and assign confidence score"""
        email_content = state['email_content']
        original_request = state['original_request']
        agent_name = state.get('agent_name', 'Email Agent')
        internal_notes = state.get('internal_notes', '')
        
        # Enhanced classification with better real-world understanding
        prompt = f"""
You are {agent_name}, an AI email assistant.

Analyze this customer email response in context:

Customer Email: {email_content}
Original System Request: {original_request}
Previous Analysis: {internal_notes}

Classify the customer's response as one of:
- affirmative: Customer provides requested information, confirms receipt, or agrees to the request (even if partial)
- clarification: Customer asks questions about the original request or needs more details to proceed
- rejection: Customer explicitly declines, says they cannot provide information, mentions they don't have it, or indicates unrealistic delays (weeks/months)
- unclear: Response is ambiguous, confusing, or doesn't clearly address the original request
- partial: Customer provides some requested information but explicitly indicates more is coming or they need time for the rest
- mixed: Customer both responds to the original request AND asks unrelated questions or brings up new topics
- out_of_context: Customer's response is completely unrelated to the original request or discusses entirely different matters
- human_request: Customer explicitly asks to speak with a human, expresses frustration with automated responses, or requests escalation

Consider real-world email patterns:
- Customers may reference previous emails ("as I mentioned", "like I said before")
- They might provide information in a conversational way rather than structured format
- They could include extra context or explanations along with requested data
- They may ask follow-up questions while still providing the requested information

Provide confidence score (0.0-1.0) based on how clearly the email fits the classification.

Respond in JSON format with these exact fields:
response_type: one of the classification types above
confidence_score: number between 0.0 and 1.0
reasoning: brief explanation of why this classification was chosen
"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            
            try:
                # Clean response content to handle potential formatting issues
                content = response.content.strip()
                if content.startswith('```json'):
                    content = content[7:]
                if content.endswith('```'):
                    content = content[:-3]
                content = content.strip()
                
                result_dict = json.loads(content)
                classification = ClassificationResult(**result_dict)
                state["response_type"] = classification.response_type
                state["confidence_score"] = classification.confidence_score
                existing_notes = state.get('internal_notes', '')
                state["internal_notes"] = existing_notes + "\n\nClassification: " + classification.reasoning
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(f"Classification JSON parsing failed: {e}, response: {response.content[:200]}")
                # Fallback classification based on keywords
                content_lower = email_content.lower()
                if any(word in content_lower for word in ['yes', 'attached', 'here is', 'provided', 'sent']):
                    state["response_type"] = "affirmative"
                    state["confidence_score"] = 0.5
                elif any(word in content_lower for word in ['question', 'clarify', 'what', 'how', 'when', 'where']):
                    state["response_type"] = "clarification"
                    state["confidence_score"] = 0.5
                else:
                    state["response_type"] = "unclear"
                    state["confidence_score"] = 0.3
        except Exception as e:
            logger.error(f"LLM invocation failed in classify_response: {e}")
            state["response_type"] = "unclear"
            state["confidence_score"] = 0.0
        
        return state
    
    def _extract_data(self, state: VendorEmailState) -> VendorEmailState:
        """Extract required attributes and handle partial data with better context"""
        required_attrs = state.get('required_attributes', [])
        collected_attrs = state.get('collected_attributes', {})
        agent_name = state.get('agent_name', 'Email Agent')
        response_type = state.get('response_type', '')
        internal_notes = state.get('internal_notes', '')
        
        # Only extract if attributes are defined
        if not required_attrs:
            state["collected_attributes"] = {}
            state["extracted_attributes"] = {}
            state["next_step"] = "success"
            state["draft_reply"] = f"Thank you for the information. We have processed your response successfully.\n\n---\nNote: This is an AI-generated response. If you would prefer to speak with a human representative, please let us know.\n\nBest regards,\n{agent_name}"
            return state
        
        attr_descriptions = "\n".join([f"- {attr.name}: {attr.description} (required: {attr.required})" for attr in required_attrs])
        
        # Enhanced extraction with better context understanding
        prompt = f"""
Analyze this customer email and extract specific information:

Customer Email: {state['email_content']}
Original System Request: {state['original_request']}
Previous Analysis: {internal_notes}
Response Type: {response_type}

Extract these specific attributes from the customer's email:
{attr_descriptions}

Instructions:
1. Look for explicit confirmations ("I have attached", "Here is", "Yes, I can provide")
2. Look for implicit confirmations (mentioning documents, data, or actions)
3. Consider conversational language ("I sent you my pay stub" = pay_stub_attached: true)
4. If customer mentions they will send something later, mark as false for now
5. If customer asks questions about an attribute, mark as null
6. Use boolean true/false for confirmation-type attributes
7. Use actual values for data-type attributes

Return ONLY a JSON object with the attribute names as keys. Use null for missing/unclear values.

Example format:
{{
  "attribute_name": true,
  "another_attribute": "actual value",
  "missing_attribute": null
}}
"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            
            # Clean response content
            content = response.content.strip()
            if content.startswith('```json'):
                content = content[7:]
            if content.endswith('```'):
                content = content[:-3]
            content = content.strip()
            
            extracted_data = json.loads(content)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parsing failed in extract_data: {e}, response: {response.content[:200]}")
            extracted_data = {}
        except Exception as e:
            logger.error(f"LLM invocation failed in extract_data: {e}")
            extracted_data = {}
        
        # Merge with previously collected attributes
        for key, value in extracted_data.items():
            if value is not None:
                collected_attrs[key] = value
        
        state["collected_attributes"] = collected_attrs
        state["extracted_attributes"] = collected_attrs
        
        # Check if all required attributes are collected
        missing_attrs = [attr for attr in required_attrs if attr.required and collected_attrs.get(attr.name) is None]
        
        if missing_attrs:
            # Generate contextual follow-up for missing attributes
            missing_descriptions = [f"{attr.name} ({attr.description})" for attr in missing_attrs]
            
            # Handle mixed responses (customer provided some info + asked questions)
            if response_type == "mixed":
                state["next_step"] = "failure"
                state["draft_reply"] = f"Thank you for the information you've provided. I can see you also had some questions. \n\nTo complete your request, we still need: {', '.join(missing_descriptions)}.\n\nCould you please provide these details? I'm also happy to answer any questions you have.\n\n---\nNote: This is an AI-generated response. If you would prefer to speak with a human representative, please let us know.\n\nBest regards,\n{agent_name}"
            else:
                state["next_step"] = "failure"
                state["draft_reply"] = f"Thank you for the information. To complete the request, we still need: {', '.join(missing_descriptions)}.\n\nCould you please provide these details?\n\n---\nNote: This is an AI-generated response. If you would prefer to speak with a human representative, please let us know.\n\nBest regards,\n{agent_name}"
        else:
            # All required attributes collected
            state["next_step"] = "success"
            if response_type == "mixed":
                state["draft_reply"] = f"Thank you for providing all the required information. We have processed your response successfully.\n\nYour request has been completed. Please do not reply to this automated message.\n\nBest regards,\n{agent_name}"
            else:
                state["draft_reply"] = f"Thank you for providing all the required information. We have processed your response successfully.\n\nYour request has been completed. Please do not reply to this automated message.\n\nBest regards,\n{agent_name}"
        
        return state
    
    def _draft_reply(self, state: VendorEmailState) -> VendorEmailState:
        """Generate contextual response for clarification requests with history"""
        agent_name = state.get('agent_name', 'Email Agent')
        conversation_id = state.get('conversation_id')
        internal_notes = state.get('internal_notes', '')
        response_type = state.get('response_type', '')
        
        # Get conversation history (limit to last 3 turns for performance)
        history_context = ""
        if conversation_id and self.store:
            if hasattr(self.store, 'get_conversation_history'):
                history = self.store.get_conversation_history(conversation_id)
            else:
                history = []
            if history:
                history_parts = ["\n\nConversation History:\n"]
                for turn in history[-3:]:
                    customer_msg = turn.get('email_content', '')[:250]
                    agent_msg = turn.get('agent_reply', '')[:200]
                    history_parts.append(f"Turn {turn['turn_number']}:\n  Customer: {customer_msg}...\n  Agent: {agent_msg}...\n\n")
                history_context = "".join(history_parts)
        
        # Enhanced reply generation with better context handling
        prompt = f"""
        You are {agent_name}, an AI email assistant responding to a customer.
        {history_context}
        
        Customer's Current Email: {state['email_content']}
        Original System Request Context: {state['original_request']}
        Analysis Notes: {internal_notes}
        Response Classification: {response_type}
        
        Draft a professional, helpful email reply that:
        
        1. **Acknowledges their specific questions or concerns**
        2. **References previous conversation context** if the customer mentions "as I said", "I already told you", "from my previous email", etc.
        3. **Provides clear, actionable information** related to their questions
        4. **Maintains a collaborative and understanding tone**
        5. **Addresses any confusion** they might have about the original request
        6. **Offers next steps** if appropriate
        
        Guidelines:
        - Be conversational but professional
        - If they reference previous emails, acknowledge that context
        - If they seem confused, provide clarification
        - If they ask follow-up questions, answer them directly
        - Keep the response focused and helpful
        
        Write only the email body content, no subject line or signatures.
        """
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            ai_disclaimer = f"\n\n---\nNote: This is an AI-generated response. If you would prefer to speak with a human representative, please let us know.\n\nBest regards,\n{agent_name}"
            state["draft_reply"] = response.content.strip() + ai_disclaimer
            state["next_step"] = "failure"  # Continue conversation
        except Exception as e:
            logger.error(f"LLM invocation failed in draft_reply: {e}")
            state["draft_reply"] = f"Thank you for your email. We're experiencing technical difficulties processing your request. A human agent will review your message and respond shortly.\n\nBest regards,\n{agent_name}"
            state["next_step"] = "human"
        
        return state
    
    def _human_escalation(self, state: VendorEmailState) -> VendorEmailState:
        """Handle cases requiring human review"""
        response_type = state.get("response_type")
        confidence = state.get("confidence_score", 0.0)
        turn_number = state.get("turn_number", 1)
        email_content = state.get("email_content", "")
        original_request = state.get("original_request", "")
        internal_notes = state.get("internal_notes", "")
        escalation_rules = state.get("escalation_rules")
        agent_name = state.get('agent_name', 'Email Agent')
        
        # Determine escalation reason
        escalation_reason = ""
        if escalation_rules and escalation_rules.keyword_definitions:
            for keyword, description in escalation_rules.keyword_definitions.items():
                # Sanitize inputs before using in prompt
                safe_email = email_content[:500].replace('"', '\"').replace('\n', ' ')
                safe_keyword = keyword.replace('"', '\"')
                safe_description = description.replace('"', '\"')
                
                prompt = f"""
Analyze if this email matches the escalation keyword criteria:

Email: {safe_email}

Keyword: {safe_keyword}
Description: {safe_description}

Does this email match the keyword meaning based on the description? Respond with only 'yes' or 'no'.
"""
                try:
                    response = self.llm.invoke([HumanMessage(content=prompt)])
                    if response.content.strip().lower().startswith('yes'):
                        escalation_reason = f"{keyword.replace('_', ' ').title()}"
                        break
                except Exception as e:
                    logger.error(f"LLM invocation failed in escalation check: {e}")
                    continue
        
        if not escalation_reason and escalation_rules and escalation_rules.max_turns and turn_number > escalation_rules.max_turns:
            escalation_reason = f"Max turns exceeded"
        
        if not escalation_reason and confidence < (escalation_rules.min_confidence_threshold if escalation_rules else 0.6):
            escalation_reason = f"Low confidence"
        
        if not escalation_reason:
            response_type_reasons = {
                "partial": "Incomplete information",
                "mixed": "Mixed response",
                "out_of_context": "Out of scope",
                "rejection": "Cannot provide",
                "unclear": "Ambiguous",
                "human_request": "Human requested"
            }
            escalation_reason = response_type_reasons.get(response_type, "Complex")
        
        # Generate comprehensive AI findings for human review
        findings_prompt = f"""
Analyze this customer email and provide a clear summary for human review:

Customer Email: {email_content}
Original Request Context: {original_request}
Previous Analysis: {internal_notes}

Provide:
1. What the customer is asking for or responding to
2. Key information they provided (if any)
3. Any concerns, issues, or special requests
4. Why this needs human attention

Be clear and detailed - this will help a human agent respond appropriately.
"""
        try:
            findings_response = self.llm.invoke([HumanMessage(content=findings_prompt)])
            findings = findings_response.content.strip()
        except Exception as e:
            logger.error(f"Failed to generate findings: {e}")
            findings = "Unable to analyze customer email due to technical issues."
        
        # Build comprehensive summary for human review
        summary = f"""=== HUMAN REVIEW REQUIRED ===

Escalation Reason: {escalation_reason}
Turn Number: {turn_number}
Confidence Score: {confidence:.2f}

AI Analysis:
{findings}

Original System Context:
{original_request}

Customer's Latest Email:
{email_content}

Recommended Action: Review the customer's request and provide an appropriate human response."""
        
        state["next_step"] = "human"
        state["draft_reply"] = summary
        
        return state
    
    def _should_escalate(self, state: VendorEmailState) -> bool:
        """Check if request should be escalated based on custom rules"""
        response_type = state.get("response_type")
        confidence = state.get("confidence_score", 0.0)
        turn_number = state.get("turn_number", 1)
        email_content = state.get("email_content", "")
        
        escalation_rules = state.get("escalation_rules")
        
        # Check keyword definitions using LLM for semantic matching
        if escalation_rules and escalation_rules.keyword_definitions:
            for keyword, description in escalation_rules.keyword_definitions.items():
                try:
                    prompt = f"""
Analyze if this email matches the escalation keyword criteria:

Email: {email_content}

Keyword: {keyword}
Description: {description}

Does this email match the keyword meaning based on the description? Respond with only 'yes' or 'no'.
"""
                    response = self.llm.invoke([HumanMessage(content=prompt)])
                    if response.content.strip().lower().startswith('yes'):
                        return True
                except Exception as e:
                    logger.error(f"LLM invocation failed in _should_escalate: {e}")
                    continue
        
        # Check max turns
        if escalation_rules and escalation_rules.max_turns and turn_number > escalation_rules.max_turns:
            return True
        
        # Check confidence threshold
        min_confidence = escalation_rules.min_confidence_threshold if escalation_rules else 0.6
        if confidence < min_confidence:
            return True
        
        # Check response type escalation
        escalation_types = escalation_rules.response_types if escalation_rules else ["rejection", "unclear", "mixed", "out_of_context", "human_request"]
        if response_type in escalation_types:
            return True
        
        return False
    
    def _route_after_classification(self, state: VendorEmailState) -> str:
        """Route based on classification and custom escalation rules"""
        response_type = state.get("response_type")
        confidence = state.get("confidence_score", 0.0)
        turn_number = state.get("turn_number", 1)
        
        # Check escalation first
        if self._should_escalate(state):
            return "human_escalation"
        
        # Enhanced routing logic for real-world scenarios
        if response_type == "affirmative":
            # Customer provided information - extract it
            if confidence > 0.5:  # Lower threshold for affirmative responses
                return "extract_data"
            else:
                return "human_escalation"
        
        elif response_type == "partial":
            # Customer provided some info but more is coming - extract what we have
            if confidence > 0.5:
                return "extract_data"
            else:
                return "human_escalation"
        
        elif response_type == "clarification":
            # Customer has questions - provide helpful response
            if confidence > 0.5 and turn_number <= 5:  # Limit clarification rounds
                return "draft_reply"
            else:
                return "human_escalation"
        
        elif response_type == "mixed":
            # Customer answered AND asked questions - extract data first
            if confidence > 0.6:
                return "extract_data"  # Will handle mixed responses in extraction
            else:
                return "human_escalation"
        
        elif response_type in ["rejection", "unclear", "out_of_context", "human_request"]:
            # These typically need human attention
            return "human_escalation"
        
        else:
            # Default to human escalation for unknown cases
            return "human_escalation"
    
    async def process_email(self, request: EmailRequest) -> AgentResponse:
        """Process email through LangGraph workflow with ChromaDB persistence"""
        try:
            # Validate and sanitize inputs
            email_content = InputSanitizer.sanitize_email_content(request.email_content, settings.max_email_length)
            agent_name = InputSanitizer.sanitize_agent_name(request.agent_name)
            
            # Ensure store is initialized
            await self._ensure_store()
            
            # Generate unique conversation ID if not provided (new conversation)
            if not request.conversation_id:
                request.conversation_id = await self._generate_unique_conversation_id(agent_name)
                turn_number = 1
                history = []
            else:
                # Existing conversation
                request.conversation_id = InputSanitizer.sanitize_conversation_id(request.conversation_id)
                # Get conversation history from storage
                if hasattr(self.store, 'get_conversation_history'):
                    if settings.storage_backend == "postgresql":
                        history = await self.store.get_conversation_history(request.conversation_id)
                    else:
                        history = self.store.get_conversation_history(request.conversation_id)
                else:
                    history = []
                turn_number = len(history) + 1
            
            # Check conversation turn limit
            if turn_number > settings.max_conversation_turns:
                raise ConversationError(f"Conversation exceeds maximum turns ({settings.max_conversation_turns})")
            
            logger.info(f"Processing email for conversation {request.conversation_id}, turn {turn_number}")
            
            # Determine original request context
            if turn_number == 1:
                # First turn: use provided system prompt as initial email
                original_request = InputSanitizer.sanitize_system_prompt(request.system_prompt) if request.system_prompt else "Initial system request"
            else:
                # Subsequent turns: get original request from first turn in history
                original_request = history[0].get('system_prompt', 'Original system request') if history else "Original system request"
            
        except (ValidationError, ValueError) as e:
            logger.warning(f"Input validation failed: {e}")
            raise ValidationError(str(e))
        except Exception as e:
            logger.error(f"Error in process_email setup: {e}")
            raise ConversationError(f"Failed to process email: {str(e)}")
        
        # Get previously collected attributes from last turn
        collected_attrs = {}
        if history:
            last_turn = history[-1]
            extracted_data = last_turn.get("extracted_data")
            if extracted_data:
                if isinstance(extracted_data, dict):
                    collected_attrs = extracted_data
                elif isinstance(extracted_data, str):
                    try:
                        collected_attrs = json.loads(extracted_data)
                    except (json.JSONDecodeError, TypeError) as e:
                        logger.warning(f"Failed to parse extracted data: {e}")
                        collected_attrs = {}
        
        # Initialize state with sanitized inputs
        initial_state = VendorEmailState(
            email_content=email_content,
            original_request=original_request,
            conversation_id=request.conversation_id,
            agent_name=agent_name or "Email Agent",
            conversation_history=[],
            required_attributes=request.required_attributes,
            escalation_rules=request.escalation_rules,
            response_type=None,
            extracted_attributes=None,
            collected_attributes=collected_attrs,
            draft_reply=None,
            internal_notes=None,
            next_step=None,
            confidence_score=None,
            turn_number=turn_number
        )
        
        # Run the graph with error handling
        try:
            final_state = await self.graph.ainvoke(initial_state)
        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            # Return error response
            return AgentResponse(
                next_step="human",
                reply=f"We're experiencing technical difficulties. A human agent will review your request.\n\nBest regards,\n{agent_name or 'Email Agent'}",
                extracted_data={},
                conversation_id=request.conversation_id,
                turn_number=turn_number
            )
        
        # Save to storage backend with full context
        try:
            # Only save system_prompt for first turn (initial email)
            system_prompt_to_save = original_request if turn_number == 1 else None
            
            if settings.storage_backend == "postgresql":
                await self.store.save_conversation_turn(
                    conversation_id=request.conversation_id,
                    turn_number=final_state["turn_number"],
                    email_content=email_content,
                    agent_reply=final_state["draft_reply"],
                    system_prompt=system_prompt_to_save,
                    extracted_data=final_state.get("extracted_attributes"),
                    metadata={
                        "next_step": final_state["next_step"],
                        "response_type": final_state.get("response_type"),
                        "confidence_score": final_state.get("confidence_score"),
                        "agent_name": agent_name or "Email Agent",
                        "has_required_attributes": bool(request.required_attributes),
                        "has_escalation_rules": bool(request.escalation_rules)
                    }
                )
            else:
                self.store.save_conversation_turn(
                    conversation_id=request.conversation_id,
                    turn_number=final_state["turn_number"],
                    email_content=email_content,
                    agent_reply=final_state["draft_reply"],
                    system_prompt=system_prompt_to_save,
                    extracted_data=final_state.get("extracted_attributes"),
                    metadata={
                        "next_step": final_state["next_step"],
                        "response_type": final_state.get("response_type"),
                        "confidence_score": final_state.get("confidence_score"),
                        "agent_name": agent_name or "Email Agent",
                        "has_required_attributes": bool(request.required_attributes),
                        "has_escalation_rules": bool(request.escalation_rules)
                    }
                )
        except DatabaseError as e:
            logger.error(f"Failed to save conversation: {e}")
            # Continue with response even if save fails
        except Exception as e:
            logger.error(f"Unexpected error saving conversation: {e}")
        
        # Format response
        return AgentResponse(
            next_step=final_state["next_step"],
            reply=final_state["draft_reply"],
            extracted_data=final_state.get("extracted_attributes"),
            conversation_id=request.conversation_id,
            turn_number=final_state["turn_number"]
        )