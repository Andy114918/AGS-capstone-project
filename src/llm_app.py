"""
LLM Application Module
Main application integrating RAG, memory, and LLM for business intelligence
"""

import os
from typing import Optional, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import LLMChain, ConversationalRetrievalChain
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import PromptTemplate
import random
import time

from src.data_processor import DataProcessor
from src.retriever import StatisticalRetriever
from src.prompts import PromptBuilder
from src.memory import MemoryManager


class InsightForgeApp:
    """
    Main application class for InsightForge BI Assistant
    Integrates RAG, memory, and LLM for comprehensive business intelligence
    """
    
    def __init__(
        self,
        data_path: str,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",  # Best free tier model
        temperature: float = 0.3,
        memory_type: str = "buffer"
    ):
        """
        Initialize InsightForge application
        
        Args:
            data_path: Path to the business data CSV file
            api_key: Google Gemini API key (or set GOOGLE_API_KEY env var)
            model_name: LLM model to use (default: gemini-2.5-flash - best free tier)
            temperature: Temperature for LLM responses
            memory_type: Type of memory ("buffer" or "summary")
        """
        # Set API key
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
        elif not os.getenv("GOOGLE_API_KEY"):
            raise ValueError("Google Gemini API key must be provided or set as GOOGLE_API_KEY environment variable")
        
        # Initialize data processor
        self.data_processor = DataProcessor(data_path)
        self.data_processor.load_data()
        self.knowledge_base = self.data_processor.create_knowledge_base()
        
        # Initialize retriever
        self.retriever = StatisticalRetriever(self.data_processor, self.knowledge_base)
        
        # Initialize LLM with error handling for model names and rate limits
        # Use models with better free tier: gemini-2.5-flash has excellent limits
        try:
            self.llm = ChatGoogleGenerativeAI(
                model=model_name,
                temperature=temperature,
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                verbose=False,  # Reduce verbosity to avoid console spam
                max_retries=3,  # Add retries for rate limit errors
                request_timeout=30  # Increase timeout
            )
            # Test the model works with a simple call
            print(f"Testing model {model_name}...")
            test_response = self.llm.invoke("Hi")
            print(f"Model {model_name} is working")
        except Exception as e:
            error_str = str(e).lower()
            print(f"Warning: Model {model_name} failed: {e}")
            
            # Try alternative models with better free tier limits
            alt_models = [
                "gemini-2.5-flash",       # Best free tier
                "gemini-2.0-flash-exp",   # Good alternative
                "gemini-1.5-flash-latest", # Latest stable
                "gemini-pro",             # Fallback
            ]
            
            for alt_model in alt_models:
                if alt_model == model_name:  # Skip the one we just tried
                    continue
                try:
                    print(f"Trying alternative model: {alt_model}...")
                    self.llm = ChatGoogleGenerativeAI(
                        model=alt_model,
                        temperature=temperature,
                        google_api_key=os.getenv("GOOGLE_API_KEY"),
                        verbose=False,
                        max_retries=3,
                        request_timeout=30
                    )
                    # Test it works
                    test_response = self.llm.invoke("Hi")
                    print(f"Successfully initialized with model: {alt_model}")
                    break
                except Exception as e2:
                    print(f"Model {alt_model} failed: {str(e2)[:100]}")
                    continue
            else:
                raise ValueError(f"Could not initialize any Gemini model. This might be due to:\n"
                               f"1. Invalid API key\n"
                               f"2. Rate limits/quota exceeded\n"
                               f"3. Network issues\n"
                               f"Original error: {e}\n\n"
                               f"TIP: If you're seeing quota errors, wait a few minutes or try:\n"
                               f"- Using gemini-2.5-flash (best free tier)\n"
                               f"- Checking your quota at: https://aistudio.google.com/")
        
        # Initialize memory
        self.memory_manager = MemoryManager(memory_type=memory_type)
        
        print("InsightForge initialized successfully!")
    
    def _build_chain(self):
        """Build the conversational retrieval chain"""
        # Use a simpler prompt that matches what ConversationalRetrievalChain expects
        # The chain passes: question, chat_history, and the retriever adds: context
        simple_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are InsightForge, an advanced AI-powered Business Intelligence Assistant.

Context from data analysis:
{context}

User Question: {question}

Provide a detailed, data-driven answer with specific metrics and actionable recommendations. Base your answer on the provided context data."""
        )
        
        # Create conversational retrieval chain without memory
        # We'll handle memory manually after getting the answer
        try:
            self.chain = ConversationalRetrievalChain.from_llm(
                llm=self.llm,
                retriever=self.retriever,
                memory=None,  # No memory to avoid format issues
                combine_docs_chain_kwargs={"prompt": simple_prompt},
                verbose=True,
                return_source_documents=True,
                output_key="answer"
            )
        except Exception as e:
            print(f"Error building chain with custom prompt: {e}")
            # Fallback: create chain without combine_docs_chain_kwargs
            try:
                self.chain = ConversationalRetrievalChain.from_llm(
                    llm=self.llm,
                    retriever=self.retriever,
                    memory=None,
                    verbose=True,
                    return_source_documents=True,
                    output_key="answer"
                )
            except Exception as e2:
                print(f"Error building fallback chain: {e2}")
                # Last resort: Use basic ConversationalRetrievalChain
                self.chain = ConversationalRetrievalChain.from_llm(
                    llm=self.llm,
                    retriever=self.retriever,
                    return_source_documents=True
                )
    

    def _invoke_with_retry(self, input_text: str) -> Any:
        """Invoke LLM with robust retries for rate limits"""
        max_retries = 3
        base_delay = 30  # Start with 30s for 429 errors
        
        for attempt in range(max_retries + 1):
            try:
                return self.llm.invoke(input_text)
            except Exception as e:
                error_str = str(e).lower()
                # Check for rate limit errors
                if "429" in error_str or "quota" in error_str or "resource_exhausted" in error_str:
                    if attempt < max_retries:
                        # Calculate delay with jitter
                        delay = base_delay * (attempt + 1) + random.uniform(1, 5)
                        print(f"Rate limit hit. Waiting {delay:.1f}s before retry {attempt + 1}/{max_retries}...")
                        time.sleep(delay)
                        continue
                
                # If it's the last attempt or not a rate limit error, re-raise
                if attempt == max_retries:
                    raise e
                raise e

    def query(self, question: str) -> Dict[str, Any]:
        """
        Query the BI assistant using direct retriever + LLM approach
        
        Args:
            question: User question
            
        Returns:
            Dictionary containing answer and metadata
        """
        try:
            # Use direct retriever + LLM approach (more reliable than chain)
            print(f"Processing question: {question}")
            
            # Step 1: Retrieve relevant documents
            docs = self.retriever.get_relevant_documents(question)
            print(f"Retrieved {len(docs)} documents")
            
            # Step 2: Build context from documents
            context = "\n\n".join([doc.page_content for doc in docs[:3]])
            
            # Step 3: Get chat history for context
            chat_history = self.memory_manager.get_chat_history()
            history_text = ""
            if chat_history:
                # Format last 2 exchanges for context
                recent_history = chat_history[-4:] if len(chat_history) > 4 else chat_history
                history_text = "\n\nRecent conversation:\n"
                for msg in recent_history:
                    role = "User" if msg.type == "human" else "Assistant"
                    history_text += f"{role}: {msg.content[:100]}...\n"
            
            # Step 4: Create prompt with context
            prompt = f"""You are InsightForge, an AI Business Intelligence Assistant analyzing business data.

Context from business data:
{context}
{history_text}

User Question: {question}

Instructions:
- Provide a detailed, data-driven answer based on the context above
- Include specific numbers and metrics from the data
- Be concise but comprehensive
- If the data shows trends or patterns, highlight them
- Provide actionable insights when relevant

Answer:"""
            
            # Step 5: Get LLM response using robust retry mechanism
            response = self._invoke_with_retry(prompt)
            answer_text = response.content if hasattr(response, 'content') else str(response)
            
            print(f"Generated answer: {answer_text[:100]}...")
            
            # Step 6: Save to memory for context
            self.memory_manager.save_context(question, answer_text)
            
            return {
                "answer": answer_text,
                "source_documents": docs,
                "question": question
            }
            
        except Exception as e:
            error_msg = str(e)
            print(f"\n=== Error in query ===")
            print(f"Error: {error_msg}")
            print(f"Question: {question}")
            import traceback
            traceback.print_exc()
            print("===================\n")
            
            return {
                "answer": f"I encountered an error processing your question. Please try rephrasing it or contact support. Error: {error_msg}",
                "source_documents": [],
                "question": question,
                "error": error_msg
            }
    
    def get_data_summary(self) -> str:
        """
        Generate comprehensive data summary
        
        Returns:
            Summary of the business data
        """
        # Get summary prompt
        prompt = PromptBuilder.get_summary_prompt()
        
        # Create summary chain
        summary_chain = LLMChain(
            llm=self.llm,
            prompt=prompt,
            verbose=True
        )
        
        # Format context from knowledge base
        context = self._format_knowledge_base_for_summary()
        
        result = summary_chain.run(context=context)
        return result
    
    def _format_knowledge_base_for_summary(self) -> str:
        """Format knowledge base as text for summary"""
        kb = self.knowledge_base
        text = "Business Data Summary:\n\n"
        
        # Overall stats
        overall = kb.get('overall_stats', {})
        text += f"Overall Performance:\n"
        text += f"- Total Sales: ${overall.get('total_sales', 0):,.2f}\n"
        text += f"- Average Sales: ${overall.get('average_sales', 0):,.2f}\n"
        text += f"- Total Transactions: {overall.get('total_transactions', 0)}\n\n"
        
        # Product stats
        text += "Product Performance:\n"
        for product, stats in kb.get('product_stats', {}).items():
            text += f"- {product}: Total=${stats['sum']:,.2f}, Avg=${stats['mean']:,.2f}\n"
        text += "\n"
        
        # Regional stats
        text += "Regional Performance:\n"
        for region, stats in kb.get('regional_stats', {}).items():
            text += f"- {region}: Total=${stats['sum']:,.2f}, Avg=${stats['mean']:,.2f}\n"
        text += "\n"
        
        # Demographic stats
        demo = kb.get('demographic_stats', {})
        text += "Customer Demographics:\n"
        for age_group, stats in demo.get('by_age_group', {}).items():
            text += f"- {age_group}: Total=${stats['sum']:,.2f}, Avg=${stats['mean']:,.2f}\n"
        
        return text
    
    def analyze_trends(self, time_period: str = "monthly") -> str:
        """
        Analyze sales trends
        
        Args:
            time_period: Time period for analysis ("daily", "monthly", "quarterly")
            
        Returns:
            Trend analysis text
        """
        prompt = PromptBuilder.get_trend_analysis_prompt()
        trend_chain = LLMChain(llm=self.llm, prompt=prompt, verbose=True)
        
        # Get relevant data
        if time_period == "monthly":
            context = str(self.knowledge_base.get('monthly_sales', {}))
        elif time_period == "quarterly":
            context = str(self.knowledge_base.get('quarterly_sales', {}))
        else:
            context = str(self.knowledge_base.get('daily_sales', {}))
        
        result = trend_chain.run(context=context, time_period=time_period)
        return result
    
    def compare_items(self, items: list) -> str:
        """
        Compare business items (products, regions, etc.)
        
        Args:
            items: List of items to compare
            
        Returns:
            Comparison analysis text
        """
        prompt = PromptBuilder.get_comparison_prompt()
        compare_chain = LLMChain(llm=self.llm, prompt=prompt, verbose=True)
        
        # Extract relevant data for comparison
        context = self._extract_comparison_data(items)
        
        result = compare_chain.run(
            context=context,
            comparison_items=", ".join(items)
        )
        return result
    
    def _extract_comparison_data(self, items: list) -> str:
        """Extract relevant data for comparison"""
        context = ""
        kb = self.knowledge_base
        
        # Check if items are products
        products = kb.get('product_stats', {})
        for item in items:
            if item in products:
                stats = products[item]
                context += f"{item}: {stats}\n"
        
        # Check if items are regions
        regions = kb.get('regional_stats', {})
        for item in items:
            if item in regions:
                stats = regions[item]
                context += f"{item}: {stats}\n"
        
        return context
    
    def get_dataframe(self):
        """Get the processed dataframe"""
        return self.data_processor.get_dataframe()
    
    def get_knowledge_base(self):
        """Get the knowledge base"""
        return self.knowledge_base
    
    def clear_memory(self):
        """Clear conversation memory"""
        self.memory_manager.clear_memory()
