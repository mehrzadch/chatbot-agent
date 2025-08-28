# QA Chatbot with LangChain and Flask Dashboard

A comprehensive question-answering chatbot powered by LangChain and OpenAI, featuring tool integration, conversation memory, performance evaluation, and a modern web dashboard.

## 🚀 Features

- **Multi-Tool Integration**: Wikipedia search, weather information, and mathematical calculations
- **Conversation Memory**: Maintains context throughout chat sessions using LangChain's ConversationBufferMemory
- **Performance Evaluation**: Comprehensive metrics and analysis with visual dashboards
- **Web Interface**: Modern Flask-based dashboard for chatbot interaction and evaluation
- **LangChain Powered**: Built with LangChain framework for robust agent functionality

## 🛠️ Architecture

### Core Components

1. **Chatbot Agent** (`chatbot/agent.py`)
   - LangChain-based agent with OpenAI LLM
   - ConversationBufferMemory for session management
   - Tool binding and execution

2. **Tools** (`chatbot/tools.py`)
   - Wikipedia search tool
   - Weather API integration (Open-Meteo)
   - Mathematical calculator with advanced functions

3. **Evaluation System** (`evaluation/`)
   - Comprehensive metrics (tool accuracy, keyword matching, response quality)
   - Evaluation dataset with 15+ test questions
   - Performance analysis across categories and difficulties

4. **Web Dashboard** (`app.py` + `templates/`)
   - Interactive chat interface
   - Real-time evaluation dashboard
   - Performance visualization with Plotly

## 📦 Installation

### Prerequisites

- Python 3.10
- OpenAI/Meteo API key

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/mehrzadch/chatbot-agent.git
   cd chatbot-agent
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp env_example.txt .env
   ```
   
   Edit `.env` file and add your keys:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   WEATHER_API_KEY = your_open_meteo_key_here
   TAVILY_API_KEY = your_tavily_api_key_here
   FLASK_SECRET_KEY=your_secret_key_here
   ```

## 🏃 Running the Application

### Start the Web Dashboard

```bash
python app.py
```

The application will be available at `http://localhost:5001`\
To release the port use `sudo kill -9 $(sudo lsof -t -i :5001)`

### Run Evaluation (Command Line)

```bash
python -m evaluation.evaluator
```

## 📊 Usage

### Web Interface

1. **Home Page** (`/`): Overview and feature descriptions
2. **Chat Interface** (`/chat`): Interactive chatbot with real-time responses
3. **Evaluation Dashboard** (`/evaluation`): Performance analysis and metrics

### Chat Examples

- **Wikipedia Search**: "Tell me about machine learning"
- **Weather Query**: "What's the weather in London? (51.5074, -0.1278)"
- **Mathematical Calculation**: "Calculate sin(pi/2) + log10(1000)"
- **Multi-tool Query**: "Tell me about Einstein and calculate E=mc² where m=1 and c=3×10⁸"

### API Endpoints

- `POST /chat`: Send message to chatbot
- `POST /clear_chat`: Clear conversation history
- `POST /run_evaluation`: Run performance evaluation
- `GET /evaluation_history`: Get evaluation history
- `GET /dataset_info`: Get evaluation dataset information

## 📈 Evaluation Metrics

The system evaluates chatbot performance using multiple metrics:

1. **Tool Accuracy**: Measures if correct tools were used (F1 score)
2. **Keyword Score**: Presence of expected keywords in responses
3. **Quality Score**: Response length and coherence assessment
4. **Success Rate**: Percentage of successful responses
5. **Overall Score**: Weighted combination of all metrics

### Evaluation Dataset

The evaluation dataset includes 15 questions across categories:
- **Wikipedia** (4 questions): General knowledge queries
- **Weather** (3 questions): Location-based weather requests
- **Calculator** (4 questions): Mathematical computations
- **Multi-tool** (2 questions): Complex queries requiring multiple tools
- **Conversational** (2 questions): General chat interactions

## 🏗️ Code Structure

```
qacb_ver1/
├── app.py                  # Flask web application
├── requirements.txt        # Python dependencies
├── env_example.txt        # Environment variables template
├── README.md              # This file
├── chatbot/               # Core chatbot implementation
│   ├── __init__.py
│   ├── agent.py          # LangChain agent with memory
│   └── tools.py          # Wikipedia, Weather, Calculator tools
├── evaluation/           # Performance evaluation system
│   ├── __init__.py
│   ├── dataset.py        # Evaluation questions dataset
│   ├── metrics.py        # Evaluation metrics and scoring
│   └── evaluator.py      # Main evaluation runner
└── templates/           # Flask HTML templates
    ├── base.html        # Base template with navigation
    ├── index.html       # Home page
    ├── chat.html        # Chat interface
    └── evaluation.html  # Evaluation dashboard
```

## 🔧 Configuration

### Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key (required)
- `WEATHER_API_KEY`: Your meteo API key (required)
- `TAVILY_API_KEY`: Your Tavily API key (required if enabling Tavily)
- `FLASK_SECRET_KEY`: Flask session secret key (optional, auto-generated if not set)

### Customization

1. **Add New Tools**: Extend `Tools` class in `chatbot/tools.py`
2. **Modify Evaluation**: Update dataset in `evaluation/dataset.py`
3. **Customize UI**: Modify templates in `templates/` directory
4. **Adjust Metrics**: Update scoring logic in `evaluation/metrics.py`

## 📊 Performance Analysis

The evaluation system provides detailed analysis:

- **Category Performance**: How well the bot handles different question types
- **Difficulty Analysis**: Performance across easy/medium/hard questions
- **Response Time**: Speed analysis for optimization
- **Tool Usage**: Accuracy of tool selection and execution

Results are saved as JSON files in `evaluation_results/` directory for historical tracking.

## 🚨 Troubleshooting

### Common Issues

1. **OpenAI API Key Error**
   - Ensure `OPENAI_API_KEY` is set in environment variables
   - Check API key validity and account credits

2. **Tool Failures**
   - Wikipedia: Check internet connection
   - Weather: Open-Meteo API might be temporarily unavailable
   - Calculator: Verify mathematical expression syntax

3. **Memory Issues**
   - Clear chat history if conversations become too long
   - Restart application to reset all memory


**Built with ❤️ using LangChain, Flask, and OpenAI**


