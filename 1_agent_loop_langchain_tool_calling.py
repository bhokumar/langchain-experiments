from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langsmith import traceable
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# ---- Tool Calling ----

@tool
def get_product_price(product_name: str) -> float:
    """a tool that looks up the price of a product."""
    # In a real implementation, this would query a database or an API.
    # Here, we'll just return a dummy price.

    print(f"Looking up price for {product_name}...")

    prices = {
        "laptop": 999.99,
        "smartphone": 499.99,
        "headphones": 199.99
    }
    return prices.get(product_name.lower(), 0.0)



@tool
def apply_discounts(price: float, discount_tier: str) -> float:
    """a tool that applies a discount to a price."""
    print(f"Applying {discount_tier} discount to price {price}...")

    discounts = {
        "bronze": 0.05,
        "silver": 0.10,
        "gold": 0.15
    }
    discount = discounts.get(discount_tier.lower(), 0.0)
    return price * (1 - discount)


# ---- Agent Loop with Tool Calling ----

@traceable(name="Langchain agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discounts]
    tools_dict = {tool.name: tool for tool in tools}
    llm = init_chat_model(f"openai:gpt-5", temperature=0)
    llm_wit_tools = llm.bind_tools(tools)

    print(f"Initial question: {question}")
    print("=" * 60)

    messages= [
        SystemMessage(content=(
            "You are a helpful assistant that can use tools to answer questions."
            "You have access to the following tools:"
            f"{', '.join(tool.name for tool in tools)}"
            "STRICT RULES: you must follow these rules exactly:"
            "1. Never Guesss or assume any product price"
            "2. Always use the get_product_price tool to look up product prices."
            "3. only call apply_discounts AFTER you have received a price"
            "4. Always use the apply_discounts tool to apply discounts, never do the math yourself."
            "5. if user does not specify a doscount tier then ask them to specify one of the following discount tiers: bronze, silver, gold."
        )),
        HumanMessage(content=question)
    ]

    for i in range(1, MAX_ITERATIONS + 1):
        print(f"Iteration {i}:")
        response = llm_wit_tools.invoke(messages)
        print(f"Model response: {response}")

        if not response.tool_calls:
            print("No more tool calls. Final answer:", response.content)
            return response.content
        
        tool_call = response.tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")
        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            print(f"Tool {tool_name} not found. Skipping tool call.")
            raise ValueError(f"Tool {tool_name} not found")

        observation = tool_to_use.invoke(tool_args)
        print(f"Observation from tool call: {observation}")
        messages.append(response)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    print("Max iterations reached. Final answer:", messages[-1].content)
    return messages[-1].content
           

if __name__ == "__main__":
    question = "What is the price of a laptop after applying a gold discount?"
    result = run_agent(question) 
    print(f"Final answer: {result}")
