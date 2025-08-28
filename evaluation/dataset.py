"""
Evaluation dataset for the QA Chatbot.
Contains test questions across different categories: Wikipedia search, Weather, and Calculator.
"""

EVALUATION_DATASET = [
    # Wikipedia questions
    {
        "id": 0,
        "question": "Calculate (2/pi)*pi",
        "category": "calculator",
        "expected_tools": ["calculate"],
        "expected_keywords": ["2", "result"],
        "difficulty": "medium"
    },
    {
        "id": 1,
        "question": "Tell me about Albert Einstein",
        "category": "wikipedia",
        "expected_tools": ["search_wikipedia"],
        "expected_keywords": ["physicist", "relativity", "Nobel", "theory"],
        "difficulty": "easy"
    },
    {
        "id": 2,
        "question": "What is machine learning?",
        "category": "wikipedia", 
        "expected_tools": ["search_wikipedia"],
        "expected_keywords": ["artificial intelligence", "algorithms", "data", "learning"],
        "difficulty": "easy"
    },
    {
        "id": 3,
        "question": "Who was the first person to walk on the moon?",
        "category": "wikipedia",
        "expected_tools": ["search_wikipedia"],
        "expected_keywords": ["Neil Armstrong", "Apollo", "moon", "1969"],
        "difficulty": "easy"
    },
    {
        "id": 4,
        "question": "What is quantum computing and how does it work?",
        "category": "wikipedia",
        "expected_tools": ["search_wikipedia"],
        "expected_keywords": ["quantum", "qubits", "superposition", "computing"],
        "difficulty": "medium"
    },
    
    # Weather questions
    {
        "id": 5,
        "question": "What's the weather like in New York? (coordinates: 40.7128, -74.0060)",
        "category": "weather",
        "expected_tools": ["get_current_temperature"],
        "expected_keywords": ["temperature", "°C", "weather"],
        "difficulty": "easy"
    },
    {
        "id": 6,
        "question": "Can you tell me the current temperature in London? Use coordinates 51.5074, -0.1278",
        "category": "weather",
        "expected_tools": ["get_current_temperature"],
        "expected_keywords": ["temperature", "°C", "London"],
        "difficulty": "easy"
    },
    {
        "id": 7,
        "question": "What's the temperature at coordinates 37.7749, -122.4194?",
        "category": "weather",
        "expected_tools": ["get_current_temperature"],
        "expected_keywords": ["temperature", "°C"],
        "difficulty": "easy"
    },
    
    # Calculator questions
    {
        "id": 8,
        "question": "What is 25 * 4 + 12?",
        "category": "calculator",
        "expected_tools": ["calculate"],
        "expected_keywords": ["112", "result"],
        "difficulty": "easy"
    },
    {
        "id": 9,
        "question": "Calculate the square root of 144",
        "category": "calculator",
        "expected_tools": ["calculate"],
        "expected_keywords": ["12", "result"],
        "difficulty": "easy"
    },
    {
        "id": 10,
        "question": "What is sin(pi/2)?",
        "category": "calculator",
        "expected_tools": ["calculate"],
        "expected_keywords": ["1", "result"],
        "difficulty": "medium"
    },
    {
        "id": 11,
        "question": "Calculate 2^10 + log10(1000)",
        "category": "calculator",
        "expected_tools": ["calculate"],
        "expected_keywords": ["1027", "result"],
        "difficulty": "medium"
    },
    
    # Multi-tool questions
    {
        "id": 12,
        "question": "Tell me about Isaac Newton and then calculate what 9.8 * 5^2 equals",
        "category": "multi-tool",
        "expected_tools": ["search_wikipedia", "calculate"],
        "expected_keywords": ["Newton", "physicist", "245", "result"],
        "difficulty": "hard"
    },
    {
        "id": 13,
        "question": "What's the weather in Paris (48.8566, 2.3522) and tell me about the Eiffel Tower?",
        "category": "multi-tool",
        "expected_tools": ["get_current_temperature", "search_wikipedia"],
        "expected_keywords": ["temperature", "°C", "Eiffel Tower", "Paris"],
        "difficulty": "hard"
    },
    
    # Conversational questions (no tools expected)
    {
        "id": 14,
        "question": "Hello, how are you today?",
        "category": "conversational",
        "expected_tools": [],
        "expected_keywords": ["hello", "good", "help"],
        "difficulty": "easy"
    },
    {
        "id": 15,
        "question": "What can you help me with?",
        "category": "conversational",
        "expected_tools": [],
        "expected_keywords": ["help", "search", "calculate", "weather"],
        "difficulty": "easy"
    }
]


def get_dataset():
    """Return the complete evaluation dataset."""
    return EVALUATION_DATASET


def get_dataset_by_category(category: str):
    """Return dataset filtered by category."""
    return [item for item in EVALUATION_DATASET if item["category"] == category]


def get_dataset_by_difficulty(difficulty: str):
    """Return dataset filtered by difficulty."""
    return [item for item in EVALUATION_DATASET if item["difficulty"] == difficulty]

