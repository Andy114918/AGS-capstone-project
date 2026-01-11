"""
Custom Retriever Module
Extracts relevant statistics and data for RAG system
"""

import pandas as pd
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun


class StatisticalRetriever(BaseRetriever):
    """
    Custom retriever that extracts relevant statistics from the knowledge base
    based on query context
    """
    
    data_processor: Any = None
    knowledge_base: Dict[str, Any] = {}
    df: Any = None
    
    def __init__(self, data_processor, knowledge_base: Dict[str, Any], **kwargs):
        """
        Initialize the StatisticalRetriever
        
        Args:
            data_processor: DataProcessor instance
            knowledge_base: Dictionary containing organized statistics
        """
        super().__init__(**kwargs)
        self.data_processor = data_processor
        self.knowledge_base = knowledge_base
        self.df = data_processor.get_dataframe()
        
    def get_relevant_documents(self, query: str) -> List[Document]:
        """
        Public method to retrieve relevant documents (for fallback)
        
        Args:
            query: User query string
            
        Returns:
            List of relevant Document objects
        """
        return self._get_relevant_documents(query, run_manager=None)
    
    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        """
        Retrieve relevant documents based on query
        
        Args:
            query: User query string
            run_manager: Callback manager
            
        Returns:
            List of relevant Document objects
        """
        query_lower = query.lower()
        documents = []
        
        # Extract relevant statistics based on query keywords
        if any(keyword in query_lower for keyword in ['sales', 'revenue', 'performance']):
            # Overall statistics
            overall = self.knowledge_base.get('overall_stats', {})
            doc_text = f"Overall Sales Statistics:\n"
            doc_text += f"Total Sales: ${overall.get('total_sales', 0):,.2f}\n"
            doc_text += f"Average Sales per Transaction: ${overall.get('average_sales', 0):,.2f}\n"
            doc_text += f"Median Sales: ${overall.get('median_sales', 0):,.2f}\n"
            doc_text += f"Standard Deviation: ${overall.get('std_sales', 0):,.2f}\n"
            doc_text += f"Total Transactions: {overall.get('total_transactions', 0)}\n"
            documents.append(Document(page_content=doc_text, metadata={"type": "overall_stats"}))
            
            # Time-based analysis
            if any(keyword in query_lower for keyword in ['month', 'monthly', 'time']):
                monthly = self.knowledge_base.get('monthly_sales', {})
                doc_text = "Monthly Sales Performance:\n"
                for period, stats in list(monthly.items())[-12:]:  # Last 12 months
                    doc_text += f"{period}: Total=${stats['sum']:,.2f}, Avg=${stats['mean']:,.2f}, Count={stats['count']}\n"
                documents.append(Document(page_content=doc_text, metadata={"type": "monthly_sales"}))
            
            if any(keyword in query_lower for keyword in ['quarter', 'quarterly']):
                quarterly = self.knowledge_base.get('quarterly_sales', {})
                doc_text = "Quarterly Sales Performance:\n"
                for period, stats in quarterly.items():
                    doc_text += f"{period}: Total=${stats['sum']:,.2f}, Avg=${stats['mean']:,.2f}, Count={stats['count']}\n"
                documents.append(Document(page_content=doc_text, metadata={"type": "quarterly_sales"}))
        
        # Product analysis
        if any(keyword in query_lower for keyword in ['product', 'widget']):
            product_stats = self.knowledge_base.get('product_stats', {})
            doc_text = "Product Performance Analysis:\n"
            for product, stats in product_stats.items():
                doc_text += f"{product}:\n"
                doc_text += f"  Total Sales: ${stats['sum']:,.2f}\n"
                doc_text += f"  Average Sales: ${stats['mean']:,.2f}\n"
                doc_text += f"  Median Sales: ${stats['median']:,.2f}\n"
                doc_text += f"  Standard Deviation: ${stats['std']:,.2f}\n"
                doc_text += f"  Transaction Count: {stats['count']}\n"
            documents.append(Document(page_content=doc_text, metadata={"type": "product_stats"}))
        
        # Regional analysis
        if any(keyword in query_lower for keyword in ['region', 'regional', 'location', 'geography']):
            regional_stats = self.knowledge_base.get('regional_stats', {})
            doc_text = "Regional Sales Analysis:\n"
            for region, stats in regional_stats.items():
                doc_text += f"{region}:\n"
                doc_text += f"  Total Sales: ${stats['sum']:,.2f}\n"
                doc_text += f"  Average Sales: ${stats['mean']:,.2f}\n"
                doc_text += f"  Median Sales: ${stats['median']:,.2f}\n"
                doc_text += f"  Standard Deviation: ${stats['std']:,.2f}\n"
                doc_text += f"  Transaction Count: {stats['count']}\n"
            documents.append(Document(page_content=doc_text, metadata={"type": "regional_stats"}))
        
        # Customer segmentation
        if any(keyword in query_lower for keyword in ['customer', 'demographic', 'age', 'gender', 'segment']):
            demo_stats = self.knowledge_base.get('demographic_stats', {})
            
            # Age group analysis
            if 'age' in query_lower or 'demographic' in query_lower:
                age_groups = demo_stats.get('by_age_group', {})
                doc_text = "Customer Segmentation by Age Group:\n"
                for age_group, stats in age_groups.items():
                    doc_text += f"{age_group}:\n"
                    doc_text += f"  Total Sales: ${stats['sum']:,.2f}\n"
                    doc_text += f"  Average Sales: ${stats['mean']:,.2f}\n"
                    doc_text += f"  Transaction Count: {stats['count']}\n"
                documents.append(Document(page_content=doc_text, metadata={"type": "age_segmentation"}))
            
            # Gender analysis
            if 'gender' in query_lower or 'demographic' in query_lower:
                gender_stats = demo_stats.get('by_gender', {})
                doc_text = "Customer Segmentation by Gender:\n"
                for gender, stats in gender_stats.items():
                    doc_text += f"{gender}:\n"
                    doc_text += f"  Total Sales: ${stats['sum']:,.2f}\n"
                    doc_text += f"  Average Sales: ${stats['mean']:,.2f}\n"
                    doc_text += f"  Transaction Count: {stats['count']}\n"
                documents.append(Document(page_content=doc_text, metadata={"type": "gender_segmentation"}))
            
            # Satisfaction analysis
            satisfaction = demo_stats.get('satisfaction_by_segment', {})
            if satisfaction:
                doc_text = "Customer Satisfaction by Segment:\n"
                for segment, score in list(satisfaction.items())[:10]:  # Top 10 segments
                    doc_text += f"{segment}: {score:.2f}/5.0\n"
                documents.append(Document(page_content=doc_text, metadata={"type": "satisfaction"}))
        
        # Statistical measures
        if any(keyword in query_lower for keyword in ['median', 'mean', 'average', 'standard deviation', 'std', 'statistic']):
            overall = self.knowledge_base.get('overall_stats', {})
            doc_text = "Key Statistical Measures:\n"
            doc_text += f"Mean Sales: ${overall.get('average_sales', 0):,.2f}\n"
            doc_text += f"Median Sales: ${overall.get('median_sales', 0):,.2f}\n"
            doc_text += f"Standard Deviation: ${overall.get('std_sales', 0):,.2f}\n"
            doc_text += f"Average Customer Satisfaction: {overall.get('average_satisfaction', 0):.2f}/5.0\n"
            doc_text += f"Median Customer Satisfaction: {overall.get('median_satisfaction', 0):.2f}/5.0\n"
            documents.append(Document(page_content=doc_text, metadata={"type": "statistical_measures"}))
        
        # If no specific match, return overall statistics
        if not documents:
            overall = self.knowledge_base.get('overall_stats', {})
            doc_text = f"Business Overview:\n"
            doc_text += f"Total Sales: ${overall.get('total_sales', 0):,.2f}\n"
            doc_text += f"Average Sales: ${overall.get('average_sales', 0):,.2f}\n"
            doc_text += f"Total Transactions: {overall.get('total_transactions', 0)}\n"
            documents.append(Document(page_content=doc_text, metadata={"type": "general"}))
        
        return documents
