import os
import requests
import datetime
import wikipedia
import math
import re
from langchain.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_function
from pydantic import BaseModel, Field
from typing import List
from tavily import TavilyClient

class OpenMeteoInput(BaseModel):
    latitude: float = Field(..., description="Latitude of the location to fetch weather data for")
    longitude: float = Field(..., description="Longitude of the location to fetch weather data for")

class SearchWikipediaInput(BaseModel):
    query: str = Field(description="query to search wikipedia about")

class SearchTavilyInput(BaseModel):
    query: str = Field(description="query to search Tavily about")

class CalculatorInput(BaseModel):
    expression: str = Field(description="Mathematical expression to evaluate (e.g., '2 + 3 * 4', 'sqrt(16)', 'sin(pi/2)')")

tavily_api_key = os.getenv('TAVILY_API_KEY')
tavily = TavilyClient(api_key=tavily_api_key)

class Tools:
    def __init__(self):

        self.tool_dict = {
            "get_current_temperature": self.get_current_temperature,
            # "search_tavily": self.search_tavily,
            "search_wikipedia": self.search_wikipedia,
            "calculate": self.calculate,
        }
        self.tool_list = [v for k, v in self.tool_dict.items()]
        self.function_list = [convert_to_openai_function(v) for k, v in self.tool_dict.items()]

    @staticmethod
    @tool(args_schema=OpenMeteoInput)
    def get_current_temperature(latitude: float, longitude: float) -> str:
        """Fetch current temperature for given coordinates, i.e. latitude and longitude."""
        BASE_URL = "https://api.open-meteo.com/v1/forecast"

        # Parameters for the request
        params = {
            'latitude': latitude,
            'longitude': longitude,
            'hourly': 'temperature_2m',
            'forecast_days': 1,
        }

        try:
            # Make the request
            response = requests.get(BASE_URL, params=params)
            
            if response.status_code == 200:
                results = response.json()
            else:
                return f"Weather API request failed with status code: {response.status_code}"

            current_utc_time = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
            time_list = [datetime.datetime.fromisoformat(time_str.replace('Z', '+00:00')) for time_str in results['hourly']['time']]
            temperature_list = results['hourly']['temperature_2m']

            closest_time_index = min(range(len(time_list)), key=lambda i: abs(time_list[i] - current_utc_time))
            current_temperature = temperature_list[closest_time_index]

            return f'The current temperature at coordinates ({latitude}, {longitude}) is {current_temperature}°C'
        
        except Exception as e:
            return f"Error fetching weather data: {str(e)}"

    # @staticmethod
    # @tool(args_schema=SearchTavilyInput)
    # def search_tavily(query: str) -> str:
    #     """Run tavily search to find content related to the query"""
    #     try:
    #         content = []
    #         search_queries = tavily.search(query=query, max_results=2)
    #         for s in search_queries['results']:
    #             content.append(s['content'])
    #         if not content:
    #             return "No good Tavily Search Result was found"
    #         return "\n\n".join(content)
    #     except Exception as e:
    #         return f"Error searching Tavily: {str(e)}"

    @staticmethod
    @tool(args_schema=SearchWikipediaInput)
    def search_wikipedia(query: str) -> str:
        """Run Wikipedia search to find pages related to the query and get page summaries."""
        try:
            page_titles = wikipedia.search(query)
            summaries = []
            for page_title in page_titles[:3]:
                try:
                    wiki_page = wikipedia.page(title=page_title, auto_suggest=False)
                    summaries.append(f"Page: {page_title}\nSummary: {wiki_page.summary}")
                except (
                    wikipedia.exceptions.PageError,
                    wikipedia.exceptions.DisambiguationError,
                ):
                    pass
            if not summaries:
                return "No good Wikipedia Search Result was found"
            return "\n\n".join(summaries)
        except Exception as e:
            return f"Error searching Wikipedia: {str(e)}"

    @staticmethod
    @tool(args_schema=CalculatorInput)
    def calculate(expression: str) -> str:
        """Perform mathematical calculations. Supports basic arithmetic, trigonometric functions, logarithms, and more."""
        
        # Replace common mathematical functions and constants
        safe_expression = expression.replace("^", "**")  # Handle exponentiation
        safe_expression = re.sub(r'\bpi\b', 'math.pi', safe_expression)
        safe_expression = re.sub(r'\be\b', 'math.e', safe_expression)
        safe_expression = re.sub(r'\bsqrt\(', 'math.sqrt(', safe_expression)
        safe_expression = re.sub(r'\bsin\(', 'math.sin(', safe_expression)
        safe_expression = re.sub(r'\bcos\(', 'math.cos(', safe_expression)
        safe_expression = re.sub(r'\btan\(', 'math.tan(', safe_expression)
        safe_expression = re.sub(r'\blog\(', 'math.log(', safe_expression)
        safe_expression = re.sub(r'\blog10\(', 'math.log10(', safe_expression)
        safe_expression = re.sub(r'\bexp\(', 'math.exp(', safe_expression)
        safe_expression = re.sub(r'\babs\(', 'abs(', safe_expression)
        
        # Define allowed names for eval
        allowed_names = {
            "__builtins__": {},
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
            "pow": pow
        }
        
        try:
            result = eval(safe_expression, allowed_names)
            return f"The result of '{expression}' is {result}"
        except Exception as e:
            return f"Error calculating '{expression}': {str(e)}"

if __name__ == '__main__':
    tool = Tools()
    print(tool.search_tavily('what is the capital of Iran?'))


