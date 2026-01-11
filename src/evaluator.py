"""
Model Evaluation Module
Applies QAEvalChain to assess model performance and accuracy
"""

from typing import List, Dict, Any, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
import os
import time


import random

class ModelEvaluator:
    """Evaluates the BI assistant model using LLM-based evaluation"""
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-2.5-flash"):
        """
        Initialize ModelEvaluator
        
        Args:
            api_key: Google Gemini API key (or set GOOGLE_API_KEY env var)
            model_name: LLM model to use for evaluation
        """
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
        elif not os.getenv("GOOGLE_API_KEY"):
            raise ValueError("Google Gemini API key must be provided or set as GOOGLE_API_KEY environment variable")
        
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            max_retries=3,
            request_timeout=30
        )
        
        # Create evaluation prompt
        eval_prompt = PromptTemplate(
            input_variables=["question", "expected_answer", "predicted_answer"],
            template="""You are evaluating a business intelligence assistant's response.

Question: {question}
Expected Answer Context: {expected_answer}
Predicted Answer: {predicted_answer}

Evaluate if the predicted answer:
1. Correctly addresses the question asked
2. Contains relevant information related to the expected answer context
3. Provides useful business insights

The predicted answer does NOT need to match the expected answer word-for-word. It should provide meaningful, accurate information that answers the question.

Respond with "YES" if the answer is correct and useful, or "NO" if it's incorrect or doesn't address the question. Then provide a brief explanation.

Format your response as: YES/NO - [explanation]

Evaluation:"""
        )
        self.eval_chain = LLMChain(llm=self.llm, prompt=eval_prompt)
    
    def _run_with_retry(self, func, **kwargs):
        """Run a function with robust retries for rate limits"""
        max_retries = 3
        base_delay = 30  # Start with 30s for 429 errors (Gemini free tier needs ~30s)
        
        for attempt in range(max_retries + 1):
            try:
                return func(**kwargs)
            except Exception as e:
                error_str = str(e).lower()
                # Check for rate limit errors
                if "429" in error_str or "quota" in error_str or "resource_exhausted" in error_str:
                    if attempt < max_retries:
                        # Calculate delay with jitter
                        delay = base_delay * (attempt + 1) + random.uniform(1, 5)
                        print(f"Rate limit hit during evaluation. Waiting {delay:.1f}s before retry {attempt + 1}/{max_retries}...")
                        time.sleep(delay)
                        continue
                
                # If it's the last attempt or not a rate limit error, re-raise
                if attempt == max_retries:
                    raise e
                raise e

    def evaluate_responses(
        self,
        examples: List[Dict[str, str]],
        predictions: List[Dict[str, str]]
    ) -> List[Dict[str, Any]]:
        """
        Evaluate model responses using QAEvalChain
        
        Args:
            examples: List of example questions and expected answers
                     Format: [{"question": "...", "answer": "..."}, ...]
            predictions: List of predicted answers
                        Format: [{"question": "...", "answer": "..."}, ...]
        
        Returns:
            List of evaluation results
        """
        # Prepare inputs for evaluation
        eval_inputs = []
        for example, prediction in zip(examples, predictions):
            eval_inputs.append({
                "question": example.get("question", ""),
                "answer": example.get("answer", ""),
                "result": prediction.get("answer", "")
            })
        
        # Run evaluation using LLM
        results = []
        for example, prediction in zip(examples, predictions):
            # Small delay between requests to be nice to the API
            time.sleep(2)
            
            try:
                # Use LLM to evaluate with robust retry
                eval_result = self._run_with_retry(
                    self.eval_chain.run,
                    question=example.get("question", ""),
                    expected_answer=example.get("answer", ""),
                    predicted_answer=prediction.get("answer", "")
                )
                
                # Parse result - look for YES/NO at the start
                eval_text = eval_result.strip().upper()
                # Check if it starts with YES (more lenient)
                is_correct = eval_text.startswith("YES") or "YES" in eval_text.split()[0:2]
                
                results.append({
                    "question": example.get("question", ""),
                    "expected_answer": example.get("answer", ""),
                    "predicted_answer": prediction.get("answer", ""),
                    "score": "YES" if is_correct else "NO",
                    "text": eval_result,
                    "correct": is_correct
                })
            except Exception as e:
                # Fallback to simple evaluation if LLM evaluation fails
                print(f"Evaluation failed after retries: {e}")
                results.append({
                    "question": example.get("question", ""),
                    "expected_answer": example.get("answer", ""),
                    "predicted_answer": prediction.get("answer", ""),
                    "score": "N/A",
                    "text": f"Evaluation error: {str(e)}",
                    "correct": False
                })
        
        # If all evaluations failed, use simple evaluation
        if not results or all(not r.get("correct", False) for r in results if r.get("score") != "N/A"):
            return self._simple_evaluation(examples, predictions)
        
        return results
    
    def _simple_evaluation(
        self,
        examples: List[Dict[str, str]],
        predictions: List[Dict[str, str]]
    ) -> List[Dict[str, Any]]:
        """
        Simple evaluation fallback
        
        Args:
            examples: List of example questions and expected answers
            predictions: List of predicted answers
        
        Returns:
            List of evaluation results
        """
        results = []
        for example, prediction in zip(examples, predictions):
            # Simple keyword-based evaluation
            expected = example.get("answer", "").lower()
            predicted = prediction.get("answer", "").lower()
            
            # Check for common keywords
            expected_keywords = set(expected.split())
            predicted_keywords = set(predicted.split())
            
            overlap = len(expected_keywords.intersection(predicted_keywords))
            similarity = overlap / len(expected_keywords) if expected_keywords else 0
            
            results.append({
                "question": example.get("question", ""),
                "expected_answer": example.get("answer", ""),
                "predicted_answer": prediction.get("answer", ""),
                "similarity_score": similarity,
                "correct": similarity > 0.3  # Threshold for correctness
            })
        
        return results
    
    def calculate_metrics(self, evaluation_results: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Calculate evaluation metrics
        
        Args:
            evaluation_results: List of evaluation results
        
        Returns:
            Dictionary of metrics
        """
        total = len(evaluation_results)
        if total == 0:
            return {
                "accuracy": 0.0,
                "total_questions": 0,
                "correct_answers": 0
            }
        
        correct = sum(1 for r in evaluation_results if r.get("correct", False))
        accuracy = correct / total if total > 0 else 0.0
        
        # Calculate average similarity if available
        similarities = [r.get("similarity_score", 0) for r in evaluation_results if "similarity_score" in r]
        avg_similarity = sum(similarities) / len(similarities) if similarities else 0.0
        
        return {
            "accuracy": accuracy,
            "total_questions": total,
            "correct_answers": correct,
            "average_similarity": avg_similarity
        }
    
    def get_sample_questions(self) -> List[Dict[str, str]]:
        """
        Get sample questions for evaluation
        
        Returns:
            List of sample question-answer pairs with realistic expected answers
        """
        return [
            {
                "question": "What is the total sales?",
                "answer": "Should provide the total sales amount in dollars, calculated from all transactions in the dataset."
            },
            {
                "question": "Which product has the highest sales?",
                "answer": "Should identify the product (Widget A, B, C, or D) with the highest total sales amount, with specific numbers."
            },
            {
                "question": "What are the sales trends over time?",
                "answer": "Should describe sales patterns over time periods (daily, monthly, or quarterly), identifying trends like increasing, decreasing, or stable patterns."
            },
            {
                "question": "How do different regions compare in sales?",
                "answer": "Should compare sales performance across regions (North, South, East, West) with specific numbers showing which region performs best."
            },
            {
                "question": "What is the customer demographic breakdown?",
                "answer": "Should provide customer segmentation by age groups and gender, showing sales distribution across different demographic segments."
            }
        ]
