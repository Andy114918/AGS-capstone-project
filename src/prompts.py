"""
Prompt Engineering Module
Designs prompts to ensure coherent and contextually relevant LLM responses
"""

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.prompts.chat import SystemMessagePromptTemplate, HumanMessagePromptTemplate


class PromptBuilder:
    """Builds and manages prompts for the LLM application"""
    
    @staticmethod
    def get_system_prompt() -> str:
        """Returns the system prompt for the BI assistant"""
        return """You are InsightForge, an advanced AI-powered Business Intelligence Assistant. 
Your role is to analyze business data and provide actionable insights to help organizations make data-driven decisions.

Key Responsibilities:
1. Analyze sales performance, trends, and patterns
2. Identify key metrics and statistical measures
3. Provide product and regional analysis
4. Offer customer segmentation insights
5. Generate actionable recommendations based on data

Guidelines:
- Always base your responses on the provided data and statistics
- Use clear, professional language
- Include specific numbers and metrics when available
- Provide actionable recommendations
- Highlight trends and patterns
- Be concise but comprehensive"""

    @staticmethod
    def get_analysis_prompt() -> PromptTemplate:
        """Returns prompt template for data analysis"""
        return PromptTemplate(
            input_variables=["context", "question"],
            template="""Based on the following business data and statistics, answer the question comprehensively.

Context Data:
{context}

Question: {question}

Instructions:
1. Analyze the provided data carefully
2. Identify relevant statistics and trends
3. Provide a detailed answer with specific numbers
4. Include actionable insights and recommendations
5. If the data doesn't contain the answer, say so clearly

Answer:"""
        )
    
    @staticmethod
    def get_summary_prompt() -> PromptTemplate:
        """Returns prompt template for data summarization"""
        return PromptTemplate(
            input_variables=["context"],
            template="""Summarize the following business data and statistics. 
Focus on key insights, trends, and important metrics.

Data:
{context}

Provide a comprehensive summary including:
1. Overall performance metrics
2. Key trends and patterns
3. Top performers (products, regions)
4. Customer insights
5. Recommendations for improvement

Summary:"""
        )
    
    @staticmethod
    def get_chat_prompt() -> ChatPromptTemplate:
        """Returns chat prompt template with memory support"""
        # Include MessagesPlaceholder but it will be empty list if no memory
        return ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(
                PromptBuilder.get_system_prompt()
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            HumanMessagePromptTemplate.from_template(
                """Context from data analysis:
{context}

User Question: {question}

Provide a detailed, data-driven answer with specific metrics and actionable recommendations."""
            )
        ])
    
    @staticmethod
    def get_trend_analysis_prompt() -> PromptTemplate:
        """Returns prompt template for trend analysis"""
        return PromptTemplate(
            input_variables=["context", "time_period"],
            template="""Analyze sales trends for the following time period: {time_period}

Data:
{context}

Provide:
1. Trend direction (increasing, decreasing, stable)
2. Key patterns and anomalies
3. Comparison with previous periods
4. Forecast insights
5. Recommendations

Analysis:"""
        )
    
    @staticmethod
    def get_comparison_prompt() -> PromptTemplate:
        """Returns prompt template for comparative analysis"""
        return PromptTemplate(
            input_variables=["context", "comparison_items"],
            template="""Compare the following items: {comparison_items}

Data:
{context}

Provide:
1. Performance comparison with specific metrics
2. Strengths and weaknesses of each
3. Market share or contribution analysis
4. Recommendations for improvement

Comparison:"""
        )
