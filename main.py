from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source of information."""
    #name: str = Field(..., description="The name of the source")
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for the agent's response."""
    answer: str = Field(description="The answer provided by the agent")
    sources: list[Source] = Field(default_factory=list, description="A list of sources used to generate the answer")


load_dotenv()  # Load environment variables from .env file


llm = ChatOpenAI(model="gpt-4", temperature=0.9)
tools = [
   TavilySearch()
]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)
def main():
   
   print("Welcome to the agent! Type 'exit' to quit.")
   response = agent.invoke({"messages": [
       SystemMessage(content="You are a helpful assistant that can search the internet."),
       HumanMessage(content="Search for 3 job posting for AI software engineer in Bay Area in san francisco on linkedin.")
   ]})

   print(f"Agent response: {response}")

if __name__ == "__main__":
    main()
