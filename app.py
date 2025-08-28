"""
Flask web application for the QA Chatbot dashboard.
Provides interfaces for chatbot interaction and evaluation display.
"""
import os
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify, session
from werkzeug.utils import secure_filename
import plotly.graph_objs as go
import plotly.utils
import pandas as pd



from chatbot.agent import QAChatbot
from evaluation.evaluator import run_evaluation, run_category_evaluation
from evaluation.dataset import get_dataset, get_dataset_by_category




app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'your-secret-key-here')

# Global chatbot instance
chatbot = None

def init_chatbot():
    """Initialize the chatbot with API key."""
    global chatbot
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        chatbot = QAChatbot(api_key)
        return True
    return False

@app.route('/')
def index():
    """Main dashboard page."""
    return render_template('index.html')

@app.route('/chat', methods=['GET', 'POST'])
def chat():
    """Chat interface page."""
    if request.method == 'GET':
        return render_template('chat.html')
    
    # Handle POST request (chat message)
    if not chatbot:
        if not init_chatbot():
            return jsonify({
                'success': False,
                'error': 'Chatbot not initialized. Please check your OpenAI API key.'
            })
    
    try:
        user_message = request.json.get('message', '')
        if not user_message:
            return jsonify({'success': False, 'error': 'No message provided'})
        
        # Get chatbot response
        response = chatbot.chat(user_message)
        
        # Get conversation history
        history = chatbot.get_conversation_history()
        
        return jsonify({
            'success': True,
            'response': response['response'],
            'tools_used': response['tools_used'],
            'history': history
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/clear_chat', methods=['POST'])
def clear_chat():
    """Clear chat history."""
    if chatbot:
        chatbot.clear_memory()
    return jsonify({'success': True})

@app.route('/evaluation')
def evaluation():
    """Evaluation dashboard page."""
    return render_template('evaluation.html')

@app.route('/run_evaluation', methods=['POST'])
def run_evaluation_endpoint():
    """Run evaluation and return results."""
    if not os.getenv('OPENAI_API_KEY'):
        return jsonify({
            'success': False,
            'error': 'OpenAI API key not configured'
        })
    
    try:
        category = request.json.get('category', 'all')
        
        if category == 'all':
            results = run_evaluation(os.getenv('OPENAI_API_KEY'))
        else:
            results = run_category_evaluation(os.getenv('OPENAI_API_KEY'), category)
        
        # Create visualizations
        charts = create_evaluation_charts(results)
        
        return jsonify({
            'success': True,
            'results': results,
            'charts': charts
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/evaluation_history')
def evaluation_history():
    """Get evaluation history from saved files."""
    try:
        results_dir = 'evaluation_results'
        if not os.path.exists(results_dir):
            return jsonify({'success': True, 'history': []})
        
        history = []
        for filename in os.listdir(results_dir):
            if filename.startswith('evaluation_results_') and filename.endswith('.json'):
                filepath = os.path.join(results_dir, filename)
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                        history.append({
                            'filename': filename,
                            'timestamp': data.get('timestamp'),
                            'overall_score': data.get('aggregate_metrics', {}).get('overall_score', 0),
                            'dataset_size': data.get('dataset_size', 0)
                        })
                except Exception as e:
                    print(f"Error reading {filename}: {e}")
        
        # Sort by timestamp descending
        history.sort(key=lambda x: x['timestamp'], reverse=True)
        
        return jsonify({'success': True, 'history': history})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def create_evaluation_charts(results):
    """Create Plotly charts for evaluation results."""
    charts = {}
    
    try:
        aggregate_metrics = results.get('aggregate_metrics', {})
        individual_results = results.get('individual_results', [])
        
        # 1. Overall Metrics Bar Chart
        metrics_names = ['Overall Score', 'Tool Accuracy', 'Keyword Score', 'Quality Score', 'Success Rate']
        metrics_values = [
            aggregate_metrics.get('overall_score', 0),
            aggregate_metrics.get('tool_accuracy', 0),
            aggregate_metrics.get('keyword_score', 0),
            aggregate_metrics.get('quality_score', 0),
            aggregate_metrics.get('success_rate', 0)
        ]
        
        fig1 = go.Figure(data=[
            go.Bar(x=metrics_names, y=metrics_values, marker_color='lightblue')
        ])
        fig1.update_layout(
            title='Overall Evaluation Metrics',
            yaxis_title='Score',
            yaxis=dict(range=[0, 1])
        )
        charts['overall_metrics'] = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)
        
        # 2. Category Performance
        if individual_results:
            df = pd.DataFrame(individual_results)
            category_scores = df.groupby('category')['overall_score'].mean()
            
            fig2 = go.Figure(data=[
                go.Bar(x=category_scores.index, y=category_scores.values, marker_color='lightgreen')
            ])
            fig2.update_layout(
                title='Performance by Category',
                xaxis_title='Category',
                yaxis_title='Average Score',
                yaxis=dict(range=[0, 1])
            )
            charts['category_performance'] = json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)
            
            # 3. Difficulty Performance
            difficulty_scores = df.groupby('difficulty')['overall_score'].mean()
            
            fig3 = go.Figure(data=[
                go.Bar(x=difficulty_scores.index, y=difficulty_scores.values, marker_color='lightcoral')
            ])
            fig3.update_layout(
                title='Performance by Difficulty',
                xaxis_title='Difficulty',
                yaxis_title='Average Score',
                yaxis=dict(range=[0, 1])
            )
            charts['difficulty_performance'] = json.dumps(fig3, cls=plotly.utils.PlotlyJSONEncoder)
            
            # 4. Response Time Distribution
            response_times = [r.get('response_time', 0) for r in individual_results]
            
            fig4 = go.Figure(data=[
                go.Histogram(x=response_times, nbinsx=10, marker_color='lightyellow')
            ])
            fig4.update_layout(
                title='Response Time Distribution',
                xaxis_title='Response Time (seconds)',
                yaxis_title='Frequency'
            )
            charts['response_time'] = json.dumps(fig4, cls=plotly.utils.PlotlyJSONEncoder)
        
    except Exception as e:
        print(f"Error creating charts: {e}")
    
    return charts

@app.route('/dataset_info')
def dataset_info():
    """Get information about the evaluation dataset."""
    try:
        dataset = get_dataset()
        
        # Count by category
        categories = {}
        difficulties = {}
        
        for item in dataset:
            cat = item.get('category', 'unknown')
            diff = item.get('difficulty', 'unknown')
            
            categories[cat] = categories.get(cat, 0) + 1
            difficulties[diff] = difficulties.get(diff, 0) + 1
        
        return jsonify({
            'success': True,
            'total_questions': len(dataset),
            'categories': categories,
            'difficulties': difficulties,
            'sample_questions': dataset[:5]  # First 5 questions as examples
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # Initialize chatbot on startup
    if not init_chatbot():
        print("Warning: Could not initialize chatbot. Please set OPENAI_API_KEY environment variable.")
    
    app.run(debug=True, host='0.0.0.0', port=5001)


