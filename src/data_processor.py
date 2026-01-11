"""
Data Processor Module
Handles data preparation, exploration, and knowledge base creation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any
import json


class DataProcessor:
    """Processes and organizes business data for analysis and retrieval"""
    
    def __init__(self, data_path: str):
        """
        Initialize the DataProcessor
        
        Args:
            data_path: Path to the CSV data file
        """
        self.data_path = data_path
        self.df = None
        self.knowledge_base = {}
        
    def load_data(self) -> pd.DataFrame:
        """Load and return the dataset"""
        self.df = pd.read_csv(self.data_path)
        # Convert Date column to datetime
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        return self.df
    
    def explore_data(self) -> Dict[str, Any]:
        """
        Explore the dataset and return key statistics
        
        Returns:
            Dictionary containing data exploration results
        """
        if self.df is None:
            self.load_data()
        
        exploration = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'data_types': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'basic_stats': self.df.describe().to_dict(),
            'date_range': {
                'start': str(self.df['Date'].min()),
                'end': str(self.df['Date'].max()),
                'total_days': (self.df['Date'].max() - self.df['Date'].min()).days
            },
            'unique_values': {
                'products': self.df['Product'].unique().tolist(),
                'regions': self.df['Region'].unique().tolist(),
                'genders': self.df['Customer_Gender'].unique().tolist()
            }
        }
        
        return exploration
    
    def create_knowledge_base(self) -> Dict[str, Any]:
        """
        Organize data into structured format suitable for retrieval and analysis
        
        Returns:
            Dictionary containing organized knowledge base
        """
        if self.df is None:
            self.load_data()
        
        # Sales performance by time period
        self.df['Year'] = self.df['Date'].dt.year
        self.df['Month'] = self.df['Date'].dt.month
        self.df['Quarter'] = self.df['Date'].dt.quarter
        
        # Time-based aggregations
        daily_sales = self.df.groupby('Date')['Sales'].agg(['sum', 'mean', 'count']).to_dict('index')
        monthly_sales = self.df.groupby(['Year', 'Month'])['Sales'].agg(['sum', 'mean', 'count']).to_dict('index')
        quarterly_sales = self.df.groupby(['Year', 'Quarter'])['Sales'].agg(['sum', 'mean', 'count']).to_dict('index')
        
        # Product analysis
        product_stats = self.df.groupby('Product')['Sales'].agg([
            'sum', 'mean', 'median', 'std', 'count'
        ]).to_dict('index')
        
        # Regional analysis
        regional_stats = self.df.groupby('Region')['Sales'].agg([
            'sum', 'mean', 'median', 'std', 'count'
        ]).to_dict('index')
        
        # Customer segmentation
        age_groups = pd.cut(self.df['Customer_Age'], bins=[0, 30, 40, 50, 60, 100], 
                           labels=['18-30', '31-40', '41-50', '51-60', '60+'])
        self.df['Age_Group'] = age_groups
        
        demographic_stats = {
            'by_age_group': self.df.groupby('Age_Group')['Sales'].agg([
                'sum', 'mean', 'count'
            ]).to_dict('index'),
            'by_gender': self.df.groupby('Customer_Gender')['Sales'].agg([
                'sum', 'mean', 'count'
            ]).to_dict('index'),
            'satisfaction_by_segment': self.df.groupby(['Age_Group', 'Customer_Gender'])['Customer_Satisfaction'].mean().to_dict()
        }
        
        # Overall statistics
        overall_stats = {
            'total_sales': float(self.df['Sales'].sum()),
            'average_sales': float(self.df['Sales'].mean()),
            'median_sales': float(self.df['Sales'].median()),
            'std_sales': float(self.df['Sales'].std()),
            'total_transactions': len(self.df),
            'average_satisfaction': float(self.df['Customer_Satisfaction'].mean()),
            'median_satisfaction': float(self.df['Customer_Satisfaction'].median())
        }
        
        # Product-Region combinations
        product_region = self.df.groupby(['Product', 'Region'])['Sales'].agg([
            'sum', 'mean', 'count'
        ]).to_dict('index')
        
        self.knowledge_base = {
            'daily_sales': {str(k): v for k, v in daily_sales.items()},
            'monthly_sales': {f"{k[0]}-{k[1]:02d}": v for k, v in monthly_sales.items()},
            'quarterly_sales': {f"{k[0]}-Q{k[1]}": v for k, v in quarterly_sales.items()},
            'product_stats': {k: {kk: float(vv) if isinstance(vv, (np.integer, np.floating)) else vv 
                                 for kk, vv in v.items()} for k, v in product_stats.items()},
            'regional_stats': {k: {kk: float(vv) if isinstance(vv, (np.integer, np.floating)) else vv 
                                  for kk, vv in v.items()} for k, v in regional_stats.items()},
            'demographic_stats': {
                'by_age_group': {str(k): {kk: float(vv) if isinstance(vv, (np.integer, np.floating)) else vv 
                                         for kk, vv in v.items()} for k, v in demographic_stats['by_age_group'].items()},
                'by_gender': {k: {kk: float(vv) if isinstance(vv, (np.integer, np.floating)) else vv 
                                 for kk, vv in v.items()} for k, v in demographic_stats['by_gender'].items()},
                'satisfaction_by_segment': {f"{k[0]}-{k[1]}": float(v) for k, v in demographic_stats['satisfaction_by_segment'].items()}
            },
            'overall_stats': overall_stats,
            'product_region': {f"{k[0]}-{k[1]}": {kk: float(vv) if isinstance(vv, (np.integer, np.floating)) else vv 
                                                  for kk, vv in v.items()} for k, v in product_region.items()}
        }
        
        return self.knowledge_base
    
    def get_dataframe(self) -> pd.DataFrame:
        """Return the processed dataframe"""
        if self.df is None:
            self.load_data()
        return self.df
    
    def get_knowledge_base(self) -> Dict[str, Any]:
        """Return the knowledge base"""
        if not self.knowledge_base:
            self.create_knowledge_base()
        return self.knowledge_base
    
    def save_knowledge_base(self, output_path: str):
        """Save knowledge base to JSON file"""
        if not self.knowledge_base:
            self.create_knowledge_base()
        
        with open(output_path, 'w') as f:
            json.dump(self.knowledge_base, f, indent=2, default=str)
