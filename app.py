"""
Streamlit UI for InsightForge
Main application interface for the AI-Powered Business Intelligence Assistant
"""

import streamlit as st
import os
from dotenv import load_dotenv
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.llm_app import InsightForgeApp
from src.visualizations import DataVisualizer
from src.evaluator import ModelEvaluator
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="InsightForge - AI Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if "app" not in st.session_state:
    st.session_state.app = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "evaluator" not in st.session_state:
    st.session_state.evaluator = None
if "api_key_valid" not in st.session_state:
    st.session_state.api_key_valid = False


@st.cache_resource
def initialize_app(api_key: str, data_path: str = "sales_data.csv", model_name: str = "gemini-2.5-flash"):
    """Initialize the InsightForge app"""
    try:
        # Handle relative paths
        if not os.path.isabs(data_path) and not os.path.exists(data_path):
            # Try data folder
            alt_path = os.path.join("data", os.path.basename(data_path))
            if os.path.exists(alt_path):
                data_path = alt_path
            elif os.path.exists("sales_data.csv"):
                data_path = "sales_data.csv"
        
        app = InsightForgeApp(
            data_path=data_path,
            api_key=api_key,
            model_name=model_name,
            temperature=0.3
        )
        return app, None
    except Exception as e:
        return None, str(e)


def main():
    """Main application function"""
    # Header
    st.markdown('<h1 class="main-header">📊 InsightForge</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Powered Business Intelligence Assistant</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input
        api_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            value=os.getenv("GOOGLE_API_KEY", ""),
            help="Enter your Google Gemini API key or set GOOGLE_API_KEY environment variable. Get one free at: https://aistudio.google.com/"
        )
        
        # Model selection
        model_choice = st.selectbox(
            "Select Model",
            [
                "gemini-2.5-flash (Recommended - Best Free Tier)",
                "gemini-2.0-flash-exp (Alternative)",
                "gemini-pro (Stable)",
            ],
            index=0,
            help="gemini-2.5-flash has excellent free tier limits"
        )
        
        # Extract model name
        model_name = model_choice.split(" ")[0]
        
        # Show rate limit info
        st.info("Free Tier Limits:\n\n"
               "- gemini-2.5-flash: Best for free tier\n"
               "- If you hit limits, wait 1 minute\n"
               "- Get API key: [AI Studio](https://aistudio.google.com/)")
        
        # Test API Key button
        if st.button("Test API Key", help="Test if your API key is working"):
            if not api_key:
                st.warning("Please enter an API key first")
            else:
                with st.spinner("Testing API key..."):
                    try:
                        test_llm = ChatGoogleGenerativeAI(
                            model=model_name,
                            google_api_key=api_key,
                            temperature=0.3,
                            max_retries=2
                        )
                        response = test_llm.invoke("Say 'OK' if you can read this.")
                        result = response.content if hasattr(response, 'content') else str(response)
                        st.success(f"API Key is WORKING with {model_name}!")
                        st.info(f"Model Response: {result[:100]}")
                        st.session_state.api_key_valid = True
                    except Exception as e:
                        error_msg = str(e)
                        st.error(f"API Key Test FAILED")
                        
                        # Check for specific error types
                        if "429" in error_msg or "quota" in error_msg.lower() or "resource_exhausted" in error_msg.lower():
                            st.warning("Rate Limit / Quota Exceeded\n\n"
                                     "Solutions:\n"
                                     "1. Wait 1-2 minutes before trying again\n"
                                     "2. Check your quota at: https://aistudio.google.com/\n"
                                     "3. Get a new API key from a different project\n"
                                     "4. Reduce request frequency")
                        elif "404" in error_msg or "not found" in error_msg.lower():
                            st.warning(f"Model '{model_name}' not found. Try 'gemini-2.5-flash' instead.")
                        elif "invalid" in error_msg.lower() or "api key" in error_msg.lower():
                            st.warning("Invalid API Key. Get a new one at: https://aistudio.google.com/")
                        else:
                            st.error(f"Error: {error_msg[:300]}")
                        st.session_state.api_key_valid = False
        
        # Show API key status
        if st.session_state.get("api_key_valid"):
            st.success("API Key validated")
        
        # Data path
        data_path = st.text_input(
            "Data Path",
            value="sales_data.csv",
            help="Path to your business data CSV file (relative to project root)"
        )
        
        # Initialize button
        if st.button("Initialize InsightForge", type="primary"):
            if not api_key:
                st.warning("Please enter an API key first")
            else:
                with st.spinner("Initializing InsightForge..."):
                    app, error = initialize_app(api_key, data_path, model_name)
                    if app:
                        st.session_state.app = app
                        st.session_state.visualizer = DataVisualizer(app.get_dataframe())
                        st.success(f"InsightForge initialized successfully with {model_name}!")
                    else:
                        st.error(f"Error: {error}")
                        if "quota" in str(error).lower() or "429" in str(error):
                            st.warning("Rate limit hit. Wait 1-2 minutes and try again.")
        
        st.divider()
        
        # Navigation
        st.header("📑 Navigation")
        page = st.radio(
            "Select Page",
            ["AI Assistant", "Visualizations", "Data Summary", "Model Evaluation"],
            label_visibility="collapsed"
        )
        
        if st.button("Clear Chat History"):
            if st.session_state.app:
                st.session_state.app.clear_memory()
            st.session_state.messages = []
            st.rerun()
    
    # Main content area
    if st.session_state.app is None:
        st.info("Please configure and initialize InsightForge in the sidebar to get started.")
        return
    
    app = st.session_state.app
    
    # Page routing
    if page == "AI Assistant":
        show_ai_assistant(app)
    elif page == "Visualizations":
        show_visualizations(app)
    elif page == "Data Summary":
        show_data_summary(app)
    elif page == "Model Evaluation":
        show_model_evaluation(app)


def show_ai_assistant(app: InsightForgeApp):
    """Display AI Assistant interface"""
    st.header("AI Business Intelligence Assistant")
    st.markdown("Ask questions about your business data and get AI-powered insights!")
    
    # Chat interface
    chat_container = st.container()
    
    with chat_container:
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input, or a question picked with a Quick Questions button
        typed = st.chat_input("Ask a question about your business data...")
        prompt = typed or st.session_state.pop("pending_question", None)
        if prompt:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Get AI response
            with st.chat_message("assistant"):
                with st.spinner("Analyzing data..."):
                    result = app.query(prompt)
                    response = result.get("answer", "I'm sorry, I couldn't generate a response.")
                    
                    st.markdown(response)
                    
                    # Show source documents if available
                    if result.get("source_documents"):
                        with st.expander("View Source Data"):
                            for i, doc in enumerate(result["source_documents"][:3], 1):
                                st.text(f"Source {i}: {doc.page_content[:200]}...")
            
            # Add assistant message
            st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Quick question suggestions
    st.divider()
    st.subheader("Quick Questions")
    quick_questions = [
        "What is the total sales?",
        "Which product performs best?",
        "Show me sales trends over time",
        "Compare regional performance",
        "What are the customer demographics?",
        "Which region has the highest sales?"
    ]
    
    cols = st.columns(3)
    for i, question in enumerate(quick_questions):
        with cols[i % 3]:
            if st.button(question, key=f"quick_{i}"):
                # Answered by the chat code above on the next run
                st.session_state.pending_question = question
                st.rerun()


def show_visualizations(app: InsightForgeApp):
    """Display data visualizations"""
    st.header("Data Visualizations")
    
    visualizer = st.session_state.get("visualizer", DataVisualizer(app.get_dataframe()))
    
    # Visualization selection
    viz_type = st.selectbox(
        "Select Visualization",
        [
            "Sales Trends Over Time",
            "Product Performance",
            "Regional Analysis",
            "Customer Demographics",
            "Product-Region Heatmap",
            "Customer Satisfaction Distribution"
        ]
    )
    
    if viz_type == "Sales Trends Over Time":
        period = st.radio("Time Period", ["daily", "monthly", "quarterly"], horizontal=True)
        fig = visualizer.plot_sales_trends(period=period, interactive=True)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_type == "Product Performance":
        fig = visualizer.plot_product_performance(interactive=True)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_type == "Regional Analysis":
        fig = visualizer.plot_regional_analysis(interactive=True)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_type == "Customer Demographics":
        fig = visualizer.plot_customer_demographics(interactive=True)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_type == "Product-Region Heatmap":
        fig = visualizer.plot_product_region_heatmap(interactive=True)
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_type == "Customer Satisfaction Distribution":
        fig = visualizer.plot_satisfaction_distribution(interactive=True)
        st.plotly_chart(fig, use_container_width=True)
    
    # Additional insights
    st.divider()
    st.subheader("Key Metrics")
    
    kb = app.get_knowledge_base()
    overall = kb.get('overall_stats', {})
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Sales", f"${overall.get('total_sales', 0):,.2f}")
    with col2:
        st.metric("Average Sales", f"${overall.get('average_sales', 0):,.2f}")
    with col3:
        st.metric("Total Transactions", f"{overall.get('total_transactions', 0):,}")
    with col4:
        st.metric("Avg Satisfaction", f"{overall.get('average_satisfaction', 0):.2f}/5.0")


def show_data_summary(app: InsightForgeApp):
    """Display comprehensive data summary"""
    st.header("Comprehensive Data Summary")
    
    if st.button("Generate Summary", type="primary"):
        with st.spinner("Generating comprehensive data summary..."):
            summary = app.get_data_summary()
            st.markdown(summary)
    
    # Data overview
    st.subheader("Data Overview")
    df = app.get_dataframe()
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Dataset Shape:**", df.shape)
        st.write("**Date Range:**", f"{df['Date'].min().date()} to {df['Date'].max().date()}")
        st.write("**Total Records:**", len(df))
    
    with col2:
        st.write("**Products:**", ", ".join(df['Product'].unique()))
        st.write("**Regions:**", ", ".join(df['Region'].unique()))
        st.write("**Customer Genders:**", ", ".join(df['Customer_Gender'].unique()))
    
    # Sample data
    st.subheader("Sample Data")
    st.dataframe(df.head(20), use_container_width=True)
    
    # Knowledge base stats
    st.subheader("Knowledge Base Statistics")
    kb = app.get_knowledge_base()
    
    with st.expander("View Knowledge Base Structure"):
        st.json(kb)


def show_model_evaluation(app: InsightForgeApp):
    """Display model evaluation interface"""
    st.header("Model Evaluation")
    st.markdown("Evaluate the performance of InsightForge using QAEvalChain")
    
    # Initialize evaluator
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if not api_key:
        st.warning("Please set your Google Gemini API key to use model evaluation.")
        return
    
    if st.session_state.evaluator is None:
        try:
            st.session_state.evaluator = ModelEvaluator(api_key=api_key)
        except Exception as e:
            st.error(f"Error initializing evaluator: {str(e)}")
            return
    
    evaluator = st.session_state.evaluator
    
    # Evaluation questions
    st.subheader("Evaluation Questions")
    
    # Use sample questions or custom
    use_samples = st.checkbox("Use Sample Questions", value=True)
    
    if use_samples:
        sample_questions = evaluator.get_sample_questions()
        st.write("Sample questions will be used for evaluation.")
    else:
        st.write("Enter custom evaluation questions:")
        num_questions = st.number_input("Number of Questions", min_value=1, max_value=10, value=5)
        sample_questions = []
        for i in range(num_questions):
            question = st.text_input(f"Question {i+1}", key=f"q_{i}")
            answer = st.text_area(f"Expected Answer {i+1}", key=f"a_{i}")
            if question and answer:
                sample_questions.append({"question": question, "answer": answer})
    
    # Run evaluation
    if st.button("Run Evaluation", type="primary"):
        if not sample_questions:
            st.warning("Please provide at least one question-answer pair.")
            return
        
        with st.spinner("Running evaluation..."):
            # Get predictions from app
            predictions = []
            for qa in sample_questions:
                result = app.query(qa["question"])
                predictions.append({
                    "question": qa["question"],
                    "answer": result.get("answer", "")
                })
            
            # Evaluate
            eval_results = evaluator.evaluate_responses(sample_questions, predictions)
            metrics = evaluator.calculate_metrics(eval_results)
            
            # Display results
            st.subheader("Evaluation Results")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
            with col2:
                st.metric("Correct Answers", f"{metrics['correct_answers']}/{metrics['total_questions']}")
            with col3:
                st.metric("Total Questions", metrics['total_questions'])
            with col4:
                if 'average_similarity' in metrics:
                    st.metric("Avg Similarity", f"{metrics['average_similarity']*100:.1f}%")
            
            # Detailed results
            st.subheader("📋 Detailed Results")
            for i, result in enumerate(eval_results, 1):
                with st.expander(f"Question {i}: {result['question']}"):
                    st.write("**Expected Answer:**", result.get('expected_answer', 'N/A'))
                    st.write("**Predicted Answer:**", result.get('predicted_answer', 'N/A'))
                    st.write("**Score:**", result.get('score', 'N/A'))
                    if result.get('correct'):
                        st.success("✅ Correct")
                    else:
                        st.error("❌ Incorrect")


if __name__ == "__main__":
    main()
