import os
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import AgentExecutor
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain.agents.format_scratchpad import format_to_openai_functions
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from .tools import Tools


class QAChatbot:
    def __init__(self, openai_api_key: str, model_name: str = "gpt-3.5-turbo"):
        """Initialize the QA Chatbot with LangChain components."""
        self.llm = ChatOpenAI(
            api_key=openai_api_key,
            model=model_name,
            temperature=0.7
        )
        
        # Initialize tools
        self.tools_handler = Tools()
        self.tools = self.tools_handler.tool_list
        self.functions = self.tools_handler.function_list
        
        # Initialize memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Create the agent
        self._create_agent()
    
    def _create_agent(self):
        """Create the LangChain agent with tools and memory."""
        
        # Create the prompt template
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a helpful AI assistant with access to various tools. 
            You can search for information, get weather data for specific locations, 
            and perform mathematical calculations. Always be friendly, informative, and helpful.
            
            Remember to use the appropriate tool for each type of question and provide clear, 
            well-formatted responses."""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # Bind functions to the LLM
        llm_with_tools = self.llm.bind(functions=self.functions)
        
        # Create the agent
        agent = (
            {
                "input": lambda x: x["input"],
                "agent_scratchpad": lambda x: format_to_openai_functions(x["intermediate_steps"]),
                "chat_history": lambda x: x["chat_history"]
            }
            | prompt
            | llm_with_tools
            | OpenAIFunctionsAgentOutputParser()
        )
        
        # Create the agent executor
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=3
        )
    
    def chat(self, user_input: str) -> Dict[str, Any]:
        """
        Process user input and return response with metadata.
        
        Args:
            user_input (str): User's question or message
            
        Returns:
            Dict containing response, tools_used, and other metadata
        """
        try:
            # Execute the agent
            result = self.agent_executor.invoke({"input": user_input})
            
            # Extract information about tools used
            tools_used = []
            if "intermediate_steps" in result:
                for step in result["intermediate_steps"]:
                    if hasattr(step[0], 'tool'):
                        tools_used.append(step[0].tool)
            
            return {
                "response": result["output"],
                "tools_used": tools_used,
                "success": True,
                "error": None
            }
            
        except Exception as e:
            return {
                "response": f"I apologize, but I encountered an error: {str(e)}",
                "tools_used": [],
                "success": False,
                "error": str(e)
            }
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get the conversation history in a formatted way."""
        history = []
        messages = self.memory.chat_memory.messages
        
        for message in messages:
            if isinstance(message, HumanMessage):
                history.append({"role": "user", "content": message.content})
            elif isinstance(message, AIMessage):
                history.append({"role": "assistant", "content": message.content})
        
        return history
    
    def clear_memory(self):
        """Clear the conversation memory."""
        self.memory.clear()
    
    def reset_session(self):
        """Reset the entire session."""
        self.clear_memory()
        # Recreate agent to ensure clean state
        self._create_agent()

