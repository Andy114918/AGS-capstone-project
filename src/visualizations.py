"""
Data Visualization Module
Creates various plots and visualizations to present insights
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional, Dict, Any
import numpy as np


class DataVisualizer:
    """Creates visualizations for business intelligence insights"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize DataVisualizer
        
        Args:
            df: Processed dataframe
        """
        self.df = df.copy()
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df['Year'] = self.df['Date'].dt.year
        self.df['Month'] = self.df['Date'].dt.month
        self.df['Quarter'] = self.df['Date'].dt.quarter
        self.df['Age_Group'] = pd.cut(
            self.df['Customer_Age'],
            bins=[0, 30, 40, 50, 60, 100],
            labels=['18-30', '31-40', '41-50', '51-60', '60+']
        )
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def plot_sales_trends(self, period: str = "monthly", interactive: bool = True):
        """
        Plot sales trends over time
        
        Args:
            period: Time period ("daily", "monthly", "quarterly")
            interactive: Whether to use Plotly (interactive) or Matplotlib
            
        Returns:
            Figure object
        """
        if period == "daily":
            data = self.df.groupby('Date')['Sales'].sum().reset_index()
            x_col = 'Date'
            title = "Daily Sales Trends"
        elif period == "monthly":
            data = self.df.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
            data['Period'] = pd.to_datetime(data[['Year', 'Month']].assign(DAY=1))
            x_col = 'Period'
            title = "Monthly Sales Trends"
        else:  # quarterly
            data = self.df.groupby(['Year', 'Quarter'])['Sales'].sum().reset_index()
            data['Period'] = data['Year'].astype(str) + '-Q' + data['Quarter'].astype(str)
            x_col = 'Period'
            title = "Quarterly Sales Trends"
        
        if interactive:
            fig = px.line(
                data,
                x=x_col,
                y='Sales',
                title=title,
                labels={'Sales': 'Total Sales ($)', x_col: 'Period'}
            )
            fig.update_layout(
                template="plotly_white",
                hovermode='x unified'
            )
            return fig
        else:
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.plot(data[x_col], data['Sales'], marker='o', linewidth=2)
            ax.set_title(title, fontsize=16, fontweight='bold')
            ax.set_xlabel('Period', fontsize=12)
            ax.set_ylabel('Total Sales ($)', fontsize=12)
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            return fig
    
    def plot_product_performance(self, interactive: bool = True):
        """
        Plot product performance comparison
        
        Args:
            interactive: Whether to use Plotly or Matplotlib
            
        Returns:
            Figure object
        """
        product_data = self.df.groupby('Product')['Sales'].agg(['sum', 'mean', 'count']).reset_index()
        product_data = product_data.sort_values('sum', ascending=False)
        
        if interactive:
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=('Total Sales by Product', 'Average Sales per Transaction'),
                specs=[[{"type": "bar"}, {"type": "bar"}]]
            )
            
            fig.add_trace(
                go.Bar(x=product_data['Product'], y=product_data['sum'],
                       name='Total Sales', marker_color='steelblue'),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Bar(x=product_data['Product'], y=product_data['mean'],
                       name='Average Sales', marker_color='lightblue'),
                row=1, col=2
            )
            
            fig.update_xaxes(title_text="Product", row=1, col=1)
            fig.update_xaxes(title_text="Product", row=1, col=2)
            fig.update_yaxes(title_text="Total Sales ($)", row=1, col=1)
            fig.update_yaxes(title_text="Average Sales ($)", row=1, col=2)
            fig.update_layout(
                title_text="Product Performance Analysis",
                template="plotly_white",
                showlegend=False,
                height=500
            )
            return fig
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            
            ax1.bar(product_data['Product'], product_data['sum'], color='steelblue')
            ax1.set_title('Total Sales by Product', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Product', fontsize=12)
            ax1.set_ylabel('Total Sales ($)', fontsize=12)
            ax1.tick_params(axis='x', rotation=45)
            
            ax2.bar(product_data['Product'], product_data['mean'], color='lightblue')
            ax2.set_title('Average Sales per Transaction', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Product', fontsize=12)
            ax2.set_ylabel('Average Sales ($)', fontsize=12)
            ax2.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            return fig
    
    def plot_regional_analysis(self, interactive: bool = True):
        """
        Plot regional sales analysis
        
        Args:
            interactive: Whether to use Plotly or Matplotlib
            
        Returns:
            Figure object
        """
        regional_data = self.df.groupby('Region')['Sales'].agg(['sum', 'mean', 'count']).reset_index()
        regional_data = regional_data.sort_values('sum', ascending=False)
        
        if interactive:
            fig = px.bar(
                regional_data,
                x='Region',
                y='sum',
                title='Regional Sales Performance',
                labels={'sum': 'Total Sales ($)', 'Region': 'Region'},
                color='sum',
                color_continuous_scale='Blues'
            )
            fig.update_layout(template="plotly_white")
            return fig
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(regional_data['Region'], regional_data['sum'], color='steelblue')
            ax.set_title('Regional Sales Performance', fontsize=16, fontweight='bold')
            ax.set_xlabel('Region', fontsize=12)
            ax.set_ylabel('Total Sales ($)', fontsize=12)
            ax.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            return fig
    
    def plot_customer_demographics(self, interactive: bool = True):
        """
        Plot customer demographics and segmentation
        
        Args:
            interactive: Whether to use Plotly or Matplotlib
            
        Returns:
            Figure object
        """
        # Age group analysis
        age_data = self.df.groupby('Age_Group')['Sales'].agg(['sum', 'mean', 'count']).reset_index()
        
        # Gender analysis
        gender_data = self.df.groupby('Customer_Gender')['Sales'].agg(['sum', 'mean', 'count']).reset_index()
        
        if interactive:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Sales by Age Group', 'Sales by Gender',
                    'Transaction Count by Age Group', 'Average Satisfaction by Gender'
                ),
                specs=[[{"type": "bar"}, {"type": "bar"}],
                       [{"type": "bar"}, {"type": "bar"}]]
            )
            
            # Age group - total sales
            fig.add_trace(
                go.Bar(x=age_data['Age_Group'], y=age_data['sum'],
                       name='Total Sales', marker_color='coral'),
                row=1, col=1
            )
            
            # Gender - total sales
            fig.add_trace(
                go.Bar(x=gender_data['Customer_Gender'], y=gender_data['sum'],
                       name='Total Sales', marker_color='lightcoral'),
                row=1, col=2
            )
            
            # Age group - count
            fig.add_trace(
                go.Bar(x=age_data['Age_Group'], y=age_data['count'],
                       name='Count', marker_color='skyblue'),
                row=2, col=1
            )
            
            # Gender - satisfaction
            satisfaction_gender = self.df.groupby('Customer_Gender')['Customer_Satisfaction'].mean()
            fig.add_trace(
                go.Bar(x=satisfaction_gender.index, y=satisfaction_gender.values,
                       name='Satisfaction', marker_color='lightgreen'),
                row=2, col=2
            )
            
            fig.update_xaxes(title_text="Age Group", row=1, col=1)
            fig.update_xaxes(title_text="Gender", row=1, col=2)
            fig.update_xaxes(title_text="Age Group", row=2, col=1)
            fig.update_xaxes(title_text="Gender", row=2, col=2)
            
            fig.update_yaxes(title_text="Total Sales ($)", row=1, col=1)
            fig.update_yaxes(title_text="Total Sales ($)", row=1, col=2)
            fig.update_yaxes(title_text="Count", row=2, col=1)
            fig.update_yaxes(title_text="Satisfaction Score", row=2, col=2)
            
            fig.update_layout(
                title_text="Customer Demographics and Segmentation",
                template="plotly_white",
                showlegend=False,
                height=800
            )
            return fig
        else:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # Age group - total sales
            axes[0, 0].bar(age_data['Age_Group'], age_data['sum'], color='coral')
            axes[0, 0].set_title('Sales by Age Group', fontsize=14, fontweight='bold')
            axes[0, 0].set_ylabel('Total Sales ($)')
            
            # Gender - total sales
            axes[0, 1].bar(gender_data['Customer_Gender'], gender_data['sum'], color='lightcoral')
            axes[0, 1].set_title('Sales by Gender', fontsize=14, fontweight='bold')
            axes[0, 1].set_ylabel('Total Sales ($)')
            
            # Age group - count
            axes[1, 0].bar(age_data['Age_Group'], age_data['count'], color='skyblue')
            axes[1, 0].set_title('Transaction Count by Age Group', fontsize=14, fontweight='bold')
            axes[1, 0].set_ylabel('Count')
            
            # Gender - satisfaction
            satisfaction_gender = self.df.groupby('Customer_Gender')['Customer_Satisfaction'].mean()
            axes[1, 1].bar(satisfaction_gender.index, satisfaction_gender.values, color='lightgreen')
            axes[1, 1].set_title('Average Satisfaction by Gender', fontsize=14, fontweight='bold')
            axes[1, 1].set_ylabel('Satisfaction Score')
            
            plt.tight_layout()
            return fig
    
    def plot_product_region_heatmap(self, interactive: bool = True):
        """
        Plot product-region performance heatmap
        
        Args:
            interactive: Whether to use Plotly or Matplotlib
            
        Returns:
            Figure object
        """
        pivot_data = self.df.groupby(['Product', 'Region'])['Sales'].sum().reset_index()
        pivot_table = pivot_data.pivot(index='Product', columns='Region', values='Sales')
        
        if interactive:
            fig = px.imshow(
                pivot_table,
                labels=dict(x="Region", y="Product", color="Sales"),
                title="Product-Region Sales Heatmap",
                color_continuous_scale="Blues",
                aspect="auto"
            )
            fig.update_layout(template="plotly_white")
            return fig
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(pivot_table, annot=True, fmt='.0f', cmap='Blues', ax=ax)
            ax.set_title('Product-Region Sales Heatmap', fontsize=16, fontweight='bold')
            plt.tight_layout()
            return fig
    
    def plot_satisfaction_distribution(self, interactive: bool = True):
        """
        Plot customer satisfaction distribution
        
        Args:
            interactive: Whether to use Plotly or Matplotlib
            
        Returns:
            Figure object
        """
        if interactive:
            fig = px.histogram(
                self.df,
                x='Customer_Satisfaction',
                nbins=30,
                title='Customer Satisfaction Distribution',
                labels={'Customer_Satisfaction': 'Satisfaction Score', 'count': 'Frequency'},
                color_discrete_sequence=['steelblue']
            )
            fig.update_layout(template="plotly_white")
            return fig
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(self.df['Customer_Satisfaction'], bins=30, color='steelblue', edgecolor='black')
            ax.set_title('Customer Satisfaction Distribution', fontsize=16, fontweight='bold')
            ax.set_xlabel('Satisfaction Score', fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            return fig
