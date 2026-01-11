"""
Example usage of InsightForge modules
Demonstrates how to use the BI assistant programmatically
"""

import os
from dotenv import load_dotenv
from src.llm_app import InsightForgeApp
from src.visualizations import DataVisualizer

# Load environment variables
load_dotenv()

def main():
    """Example usage"""
    # Initialize the app
    print("Initializing InsightForge...")
    app = InsightForgeApp(
        data_path="sales_data.csv",
        api_key=os.getenv("GOOGLE_API_KEY"),
        model_name="gemini-pro",
        temperature=0.3
    )
    
    print("\n" + "="*50)
    print("Example Queries")
    print("="*50)
    
    # Example queries
    questions = [
        "What is the total sales?",
        "Which product has the highest sales?",
        "Compare sales performance across different regions",
        "What are the customer demographics?"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        print("-" * 50)
        result = app.query(question)
        print(f"Answer: {result['answer']}")
        print()
    
    # Generate data summary
    print("\n" + "="*50)
    print("Data Summary")
    print("="*50)
    summary = app.get_data_summary()
    print(summary)
    
    # Create visualizations
    print("\n" + "="*50)
    print("Creating Visualizations...")
    print("="*50)
    visualizer = DataVisualizer(app.get_dataframe())
    
    # Note: In a script, you'd save the figures
    # For example:
    # fig = visualizer.plot_sales_trends(period="monthly", interactive=False)
    # fig.savefig("sales_trends.png")
    
    print("Visualizations can be created using the visualizer object.")
    print("Use the Streamlit app (streamlit run app.py) for interactive visualizations.")


if __name__ == "__main__":
    main()
