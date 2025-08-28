# -*- coding: utf-8 -*-
"""
Evaluation module for the QA Chatbot.
Provides comprehensive evaluation capabilities across different categories and metrics.
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, List, Any, Optional
import re

from langchain_openai import ChatOpenAI
from chatbot.agent import QAChatbot
from evaluation.dataset import get_dataset, get_dataset_by_category
from evaluation.llm_judge import llm_judge_template, llm_judge_parser



class EvaluationResult:
    """Class to hold individual evaluation results."""
    def __init__(self, question_id: int, category: str, difficulty: str,
                 tool_accuracy: float, keyword_score: float, quality_score: float,
                 success_score: float, overall_score: float, response_length: int,
                 tools_used: List[str], expected_tools: List[str], 
                 response_text: str, response_time: float):
        self.question_id = question_id
        self.category = category
        self.difficulty = difficulty
        self.tool_accuracy = tool_accuracy
        self.keyword_score = keyword_score
        self.quality_score = quality_score
        self.success_score = success_score
        self.overall_score = overall_score
        self.response_length = response_length
        self.tools_used = tools_used
        self.expected_tools = expected_tools
        self.response_text = response_text
        self.response_time = response_time


class ChatbotEvaluator:
    """Evaluator class for comprehensive chatbot assessment."""
    
    def __init__(self, openai_api_key: str, model_name: str = "gpt-3.5-turbo"):
        """Initialize the evaluator with a chatbot instance."""
        self.chatbot = QAChatbot(openai_api_key, model_name)
        self.model_name = model_name
        self.openai_api_key =openai_api_key

        self.model = ChatOpenAI(
            api_key=openai_api_key,
            model=model_name,
            temperature=0.7
        )

        
    def evaluate_single_question(self, question_data: Dict[str, Any]) -> EvaluationResult:
        """
        Evaluate a single question and return detailed results.
        
        Args:
            question_data: Dictionary containing question info from dataset
            
        Returns:
            EvaluationResult object with all metrics
        """
        question_id = question_data["id"]
        question = question_data["question"]
        category = question_data["category"]
        difficulty = question_data["difficulty"]
        expected_tools = question_data["expected_tools"]
        expected_keywords = question_data["expected_keywords"]
        
        # Record start time
        start_time = time.time()
        
        # Get chatbot response
        try:
            response = self.chatbot.chat(question)
            response_time = time.time() - start_time
            
            if response["success"]:
                response_text = response["response"]
                tools_used = response["tools_used"]
                success_score = 1.0
            else:
                response_text = response["response"]
                tools_used = []
                success_score = 0.0
                
        except Exception as e:
            response_time = time.time() - start_time
            response_text = f"Error: {str(e)}"
            tools_used = []
            success_score = 0.0
        
        # Calculate metrics
        quality_score = self._calculate_quality_score(question_data, response)
        tool_accuracy = self._calculate_tool_accuracy(tools_used, expected_tools)
        keyword_score = self._calculate_keyword_score(response_text, expected_keywords)

        
        # Calculate overall score (weighted average)
        overall_score = (
            0.3 * tool_accuracy +
            0.3 * keyword_score +
            0.2 * quality_score +
            0.2 * success_score
        )
        
        return EvaluationResult(
            question_id=question_id,
            category=category,
            difficulty=difficulty,
            tool_accuracy=tool_accuracy,
            keyword_score=keyword_score,
            quality_score=quality_score,
            success_score=success_score,
            overall_score=overall_score,
            response_length=len(response_text),
            tools_used=tools_used,
            expected_tools=expected_tools,
            response_text=response_text,
            response_time=response_time
        )
    
    def _calculate_tool_accuracy(self, tools_used: List[str], expected_tools: List[str]) -> float:
        """Calculate accuracy of tool usage."""
        if not expected_tools:
            # If no tools expected, perfect score if no tools used
            return 1.0 if not tools_used else 0.8
        
        if not tools_used:
            # Expected tools but none used
            return 0.0
        
        # Calculate overlap between expected and used tools
        expected_set = set(expected_tools)
        used_set = set(tools_used)
        
        # Precision: how many used tools were expected
        if used_set:
            precision = len(expected_set.intersection(used_set)) / len(used_set)
        else:
            precision = 0.0
        
        # Recall: how many expected tools were used
        if expected_set:
            recall = len(expected_set.intersection(used_set)) / len(expected_set)
        else:
            recall = 1.0
        
        # F1 score
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        return f1
    
    def _calculate_keyword_score(self, response_text: str, expected_keywords: List[str]) -> float:
        """Calculate how many expected keywords are present in the response."""
        if not expected_keywords:
            return 1.0
        
        response_lower = response_text.lower()
        found_keywords = 0
        
        for keyword in expected_keywords:
            if keyword.lower() in response_lower:
                found_keywords += 1
        
        return found_keywords / len(expected_keywords)
    
    def _calculate_quality_score(self, question_data: dict, answer_data: dict)-> float:
        """
        Calculate response quality based on length, coherence, and relevance.
        This is a simplified heuristic-based approach.
        """
        score = 0.0

        try:
            prompt = llm_judge_template.format(input_question=question_data, chatbot_response=answer_data)
            response = self.model.invoke(prompt)
            score = llm_judge_parser.parse(response.content).score
        except:
            print('LLM judge error: question_id={}'.format(question_data['id']))
            score = 1

        
        return min(score/2, 1.0)
    
    def _category_specific_quality(self, response_text: str, category: str) -> float:
        """Apply category-specific quality checks."""
        response_lower = response_text.lower()
        
        if category == "calculator":
            # Should contain numbers or mathematical expressions
            has_numbers = bool(re.search(r'\d+', response_text))
            has_math_terms = any(term in response_lower for term in ['result', 'equals', 'calculate', '='])
            return 1.0 if (has_numbers and has_math_terms) else 0.5
            
        elif category == "weather":
            # Should contain temperature information
            has_temp = any(term in response_lower for term in ['temperature', '°c', 'celsius', 'weather'])
            has_numbers = bool(re.search(r'\d+', response_text))
            return 1.0 if (has_temp and has_numbers) else 0.5
            
        elif category == "wikipedia":
            # Should be informative and contain factual content
            # Check for typical Wikipedia-style content
            wiki_indicators = ['born', 'died', 'known for', 'theory', 'developed', 'discovered', 'invented']
            has_wiki_content = any(term in response_lower for term in wiki_indicators)
            return 1.0 if has_wiki_content else 0.7
            
        elif category == "conversational":
            # Should be friendly and helpful
            friendly_terms = ['hello', 'help', 'assist', 'glad', 'happy', 'welcome']
            has_friendly = any(term in response_lower for term in friendly_terms)
            return 1.0 if has_friendly else 0.7
            
        else:
            # Default scoring for other categories
            return 0.8
    
    def _basic_coherence_check(self, response_text: str) -> float:
        """Basic coherence check based on sentence structure."""
        if not response_text.strip():
            return 0.0
        
        # Check for basic sentence structure
        sentences = response_text.split('.')
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0.5
        
        # Simple checks
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
        
        # Prefer sentences that are not too short or too long
        if 3 <= avg_sentence_length <= 25:
            return 1.0
        elif 1 <= avg_sentence_length <= 35:
            return 0.8
        else:
            return 0.6


def run_evaluation(openai_api_key: str, model_name: str = "gpt-3.5-turbo") -> Dict[str, Any]:
    """
    Run complete evaluation on the entire dataset.
    
    Args:
        openai_api_key: OpenAI API key
        model_name: Model to evaluate (default: gpt-3.5-turbo)
        
    Returns:
        Dictionary containing individual results and aggregate metrics
    """
    evaluator = ChatbotEvaluator(openai_api_key, model_name)
    dataset = get_dataset()
    
    print(f"🔍 Starting evaluation with {len(dataset)} questions...")
    
    individual_results = []
    total_start_time = time.time()
    
    for i, question_data in enumerate(dataset, 1):
        print(f"📝 Evaluating question {i}/{len(dataset)}: {question_data['question'][:50]}...")
        
        result = evaluator.evaluate_single_question(question_data)
        individual_results.append({
            "question_id": result.question_id,
            "category": result.category,
            "difficulty": result.difficulty,
            "tool_accuracy": result.tool_accuracy,
            "keyword_score": result.keyword_score,
            "quality_score": result.quality_score,
            "success_score": result.success_score,
            "overall_score": result.overall_score,
            "response_length": result.response_length,
            "tools_used": result.tools_used,
            "expected_tools": result.expected_tools,
            "response_text": result.response_text,
            "response_time": result.response_time
        })
        
        # Clear chatbot memory between questions to avoid context bleeding
        evaluator.chatbot.clear_memory()
    
    total_evaluation_time = time.time() - total_start_time
    
    # Calculate aggregate metrics
    aggregate_metrics = _calculate_aggregate_metrics(individual_results, total_evaluation_time)
    
    # Create final results dictionary
    results = {
        "individual_results": individual_results,
        "aggregate_metrics": aggregate_metrics,
        "dataset_size": len(dataset),
        "timestamp": datetime.now().isoformat(),
        "model_name": model_name,
        "evaluation_version": "1.0"
    }
    
    # Save results to file
    _save_results(results)
    
    print(f"✅ Evaluation completed! Overall score: {aggregate_metrics['overall_score']:.3f}")
    
    return results


def run_category_evaluation(openai_api_key: str, category: str, model_name: str = "gpt-3.5-turbo") -> Dict[str, Any]:
    """
    Run evaluation on a specific category.
    
    Args:
        openai_api_key: OpenAI API key
        category: Category to evaluate
        model_name: Model to evaluate (default: gpt-3.5-turbo)
        
    Returns:
        Dictionary containing individual results and aggregate metrics for the category
    """
    evaluator = ChatbotEvaluator(openai_api_key, model_name)
    dataset = get_dataset_by_category(category)
    
    if not dataset:
        raise ValueError(f"No questions found for category: {category}")
    
    print(f"🔍 Starting evaluation for category '{category}' with {len(dataset)} questions...")
    
    individual_results = []
    total_start_time = time.time()
    
    for i, question_data in enumerate(dataset, 1):
        print(f"📝 Evaluating question {i}/{len(dataset)}: {question_data['question'][:50]}...")
        
        result = evaluator.evaluate_single_question(question_data)
        individual_results.append({
            "question_id": result.question_id,
            "category": result.category,
            "difficulty": result.difficulty,
            "tool_accuracy": result.tool_accuracy,
            "keyword_score": result.keyword_score,
            "quality_score": result.quality_score,
            "success_score": result.success_score,
            "overall_score": result.overall_score,
            "response_length": result.response_length,
            "tools_used": result.tools_used,
            "expected_tools": result.expected_tools,
            "response_text": result.response_text,
            "response_time": result.response_time
        })
        
        # Clear chatbot memory between questions
        evaluator.chatbot.clear_memory()
    
    total_evaluation_time = time.time() - total_start_time
    
    # Calculate aggregate metrics
    aggregate_metrics = _calculate_aggregate_metrics(individual_results, total_evaluation_time)
    
    # Create final results dictionary
    results = {
        "individual_results": individual_results,
        "aggregate_metrics": aggregate_metrics,
        "dataset_size": len(dataset),
        "category": category,
        "timestamp": datetime.now().isoformat(),
        "model_name": model_name,
        "evaluation_version": "1.0"
    }
    
    # Save results to file
    _save_results(results, f"category_{category}")
    
    print(f"✅ Category evaluation completed! Overall score: {aggregate_metrics['overall_score']:.3f}")
    
    return results


def _calculate_aggregate_metrics(individual_results: List[Dict[str, Any]], total_time: float) -> Dict[str, Any]:
    """Calculate aggregate metrics from individual results."""
    if not individual_results:
        return {}
    
    # Basic aggregations
    overall_scores = [r["overall_score"] for r in individual_results]
    tool_accuracies = [r["tool_accuracy"] for r in individual_results]
    keyword_scores = [r["keyword_score"] for r in individual_results]
    quality_scores = [r["quality_score"] for r in individual_results]
    success_scores = [r["success_score"] for r in individual_results]
    response_lengths = [r["response_length"] for r in individual_results]
    response_times = [r["response_time"] for r in individual_results]
    
    aggregate_metrics = {
        "overall_score": sum(overall_scores) / len(overall_scores),
        "tool_accuracy": sum(tool_accuracies) / len(tool_accuracies),
        "keyword_score": sum(keyword_scores) / len(keyword_scores),
        "quality_score": sum(quality_scores) / len(quality_scores),
        "success_rate": sum(success_scores) / len(success_scores),
        "average_response_length": sum(response_lengths) / len(response_lengths),
        "total_evaluation_time": total_time,
        "average_response_time": sum(response_times) / len(response_times)
    }
    
    # Category-specific scores
    categories = {}
    for result in individual_results:
        cat = result["category"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(result["overall_score"])
    
    for cat, scores in categories.items():
        aggregate_metrics[f"{cat}_score"] = sum(scores) / len(scores)
    
    # Difficulty-specific scores
    difficulties = {}
    for result in individual_results:
        diff = result["difficulty"]
        if diff not in difficulties:
            difficulties[diff] = []
        difficulties[diff].append(result["overall_score"])
    
    for diff, scores in difficulties.items():
        aggregate_metrics[f"{diff}_score"] = sum(scores) / len(scores)
    
    return aggregate_metrics


def _save_results(results: Dict[str, Any], suffix: str = "") -> None:
    """Save evaluation results to a JSON file."""
    # Create results directory if it doesn't exist
    results_dir = "evaluation_results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if suffix:
        filename = f"evaluation_results_{suffix}_{timestamp}.json"
    else:
        filename = f"evaluation_results_{timestamp}.json"
    
    filepath = os.path.join(results_dir, filename)
    
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"💾 Results saved to: {filepath}")
    except Exception as e:
        print(f"⚠️  Warning: Could not save results to file: {e}")


# Convenience functions for quick evaluation
def quick_evaluation(openai_api_key: str, category: Optional[str] = None, model_name: str = "gpt-3.5-turbo") -> None:
    """
    Run a quick evaluation and print summary results.
    
    Args:
        openai_api_key: OpenAI API key
        category: Optional category to evaluate (if None, evaluates all)
        model_name: Model to evaluate
    """
    try:
        if category:
            results = run_category_evaluation(openai_api_key, category, model_name)
        else:
            results = run_evaluation(openai_api_key, model_name)
        
        # Print summary
        metrics = results["aggregate_metrics"]
        print("\n" + "="*50)
        print("📊 EVALUATION SUMMARY")
        print("="*50)
        print(f"Overall Score: {metrics['overall_score']:.3f}")
        print(f"Tool Accuracy: {metrics['tool_accuracy']:.3f}")
        print(f"Keyword Score: {metrics['keyword_score']:.3f}")
        print(f"Quality Score: {metrics['quality_score']:.3f}")
        print(f"Success Rate: {metrics['success_rate']:.3f}")
        print(f"Average Response Time: {metrics['average_response_time']:.2f}s")
        print(f"Total Questions: {results['dataset_size']}")
        print("="*50)
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")


if __name__ == "__main__":
    # Example usage
    import sys
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ Error: OPENAI_API_KEY not found in environment variables")
        sys.exit(1)
    
    # Run quick evaluation
    print("🚀 Running quick evaluation...")
    quick_evaluation(api_key)
