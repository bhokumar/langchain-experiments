import re
from typing import List, Tuple, Union

from dotenv import load_dotenv
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import BaseOutputParser
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.tools.render import render_text_description
from langchain_openai import ChatOpenAI
from callbacks import AgentCallbackHandler    


def format_log_to_str(intermediate_steps: List[Tuple[AgentAction, str]]) -> str:
    """Format a list of (AgentAction, observation) tuples into a ReAct scratchpad string."""
    log = ""
    for action, observation in intermediate_steps:
        log += action.log
        log += f"\nObservation: {observation}\nThought:"
    return log


class ReActSingleInputOutputParser(BaseOutputParser):
    """Parses ReAct-style LLM output into AgentAction or AgentFinish."""

    def parse(self, text: str) -> Union[AgentAction, AgentFinish]:
        if isinstance(text, BaseMessage):
            text = text.content
        if "Final Answer:" in text:
            return AgentFinish(
                return_values={"output": text.split("Final Answer:")[-1].strip()},
                log=text,
            )
        match = re.search(r"Action\s*:(.*?)\nAction\s*Input\s*:(.*)", text, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse LLM output: {text!r}")
        action = match.group(1).strip()
        action_input = match.group(2).strip().strip('"')
        return AgentAction(tool=action, tool_input=action_input, log=text)

load_dotenv()  # Load environment variables from .env file


@tool
def get_text_length(text: str) -> int:
    """a tool that calculates the length of a given text."""
    print(f"Calculating length of text: {text}")
    return len(text)

if __name__ == "__main__":
    print("Hello React langchain")

    tools = [get_text_length]
    tool_names = ", ".join([tool.name for tool in tools])
    tools_dict = {tool.name: tool for tool in tools}
    
    template = """
        Answer the following questions as best you can. You have access to the following tools:

        {tools}

        Use the following format:

        Question: the input question you must answer
        Thought: you should always think about what to do
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer
        Final Answer: the final answer to the original input question

        Begin!

        Question: {input}
        Thought: {agent_scratchpad}
    """

    prompt = PromptTemplate.from_template(template).partial(tools=render_text_description(tools), tool_names=tool_names)
    llm = ChatOpenAI(temperature=0, stop=["\nObservation:"], callbacks=[AgentCallbackHandler()])
    
    question = "What is the length of the text 'Hello, world!'?"

    intermediate_steps = []  # This will hold the intermediate steps (Thoughts, Actions, Observations)

    agent = {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_log_to_str(x.get("agent_scratchpad", ""))
        }|prompt | llm | ReActSingleInputOutputParser()
   
    agent_step: Union[AgentAction, AgentFinish] = agent.invoke({"input": question, "agent_scratchpad": intermediate_steps})
     
    if isinstance(agent_step, AgentAction):
        tool_name = agent_step.tool
        tool_to_use = tools_dict[tool_name]
        tool_input = agent_step.tool_input
        observation = tool_to_use.func(tool_input)
        print(f"Observation from tool '{tool_name}': {observation}")
        intermediate_steps.append((agent_step, str(observation)))
    
    if isinstance(agent_step, AgentFinish):
        print(f"Final answer: {agent_step.return_values['output']}")



