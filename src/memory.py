"""
Memory Integration Module
Enables the model to retain and use contextual information from previous interactions
"""

from langchain_classic.memory import ConversationBufferMemory, ConversationSummaryMemory
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from typing import Optional
import os


class MemoryManager:
    """Manages conversation memory for contextual interactions"""
    
    def __init__(self, memory_type: str = "buffer", session_id: Optional[str] = None):
        """
        Initialize MemoryManager
        
        Args:
            memory_type: Type of memory ("buffer" or "summary")
            session_id: Optional session ID for Streamlit chat history
        """
        self.memory_type = memory_type
        self.session_id = session_id or "default_session"
        self.memory = None
        self._initialize_memory()
    
    def _initialize_memory(self):
        """Initialize the appropriate memory type"""
        if self.memory_type == "summary":
            # Use summary memory for longer conversations
            self.memory = ConversationSummaryMemory(
                llm=None,  # Will be set when LLM is available
                return_messages=True,
                memory_key="chat_history",
                input_key="question",
                output_key="answer"
            )
        else:
            # Use buffer memory for shorter, more precise conversations
            self.memory = ConversationBufferMemory(
                return_messages=True,
                memory_key="chat_history",
                input_key="question",
                output_key="answer"
            )
    
    def get_memory(self):
        """Get the memory instance"""
        return self.memory
    
    def get_chat_history(self):
        """Get chat history as messages"""
        if self.memory:
            return self.memory.chat_memory.messages
        return []
    
    def save_context(self, input_text: str, output_text: str):
        """Save a conversation turn to memory"""
        if self.memory:
            self.memory.save_context(
                {"question": input_text},
                {"answer": output_text}
            )
    
    def clear_memory(self):
        """Clear the conversation memory"""
        if self.memory:
            self.memory.clear()
    
    def get_memory_variables(self) -> dict:
        """Get memory variables for chain"""
        if self.memory:
            return self.memory.load_memory_variables({})
        return {"chat_history": []}
