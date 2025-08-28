from pydantic import BaseModel, Field, validator
from langchain.output_parsers import PydanticOutputParser

llm_judge_template = """
You are an expert in scoring the performance of a chatbot in answering across multiple tasks.
Remember, the score can be 0 (not correct), 1 (partially correct), or 2 (fully correct).
Information about input question such as "question", "category", "expected_tools" and "expected_keywords" are provided.
Information about chatbot response such as "response" and "used_tools" are provided.
The output should be formated as a json with field "score", where the possible values are 0, 1, 2.
No explanation is needed"

input_question
---
{input_question}


chatbot_response
---
{chatbot_response}

output:"""


class LLMJudge(BaseModel):
    score: int = Field(description="evaluation score'.")
llm_judge_parser = PydanticOutputParser(pydantic_object=LLMJudge)