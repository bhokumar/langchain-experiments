import re
import inspect
from dotenv import load_dotenv


load_dotenv()  # Load environment variables from .env file

from langchain import messages
from langsmith import traceable
import ollama


MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# ---- Tool Calling ----

@traceable(run_type="tool")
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



@traceable(run_type="tool")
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

# Difference 2: Without @tool we must manually define the JSON schema for each function
# This is what the @tool decorator does under the hood, it generates a JSON schema for the function signature and arguments
# from the function signature and docstring. This is required for the model to know how to call the function and what arguments to pass.
# With @tool, we can simply define the function and the decorator will handle the rest.

tools = { "get_product_price": get_product_price, "apply_discounts": apply_discounts }


def get_tool_descriptions(tools):
    descriptions = []
    for name, func in tools.items():
       original_function = getattr(func, "__wrapped__", func)  # Get the original function if it's decorated
       signature = inspect.signature(original_function)
       docstriung = inspect.getdoc(original_function) or ""
       description = f"{name}: {signature} - {docstriung}"
       descriptions.append(description)
    return "\n".join(descriptions)
# ---- Agent Loop with Tool Calling ----

tool_descriptions = get_tool_descriptions(tools)
tool_names = ", ".join(tools.keys())

react_propmpt = """
"STRICT RULES: you must follow these rules exactly:"
            "1. Never Guesss or assume any product price"
            "2. Always use the get_product_price tool to look up product prices."
            "3. only call apply_discounts AFTER you have received a price"
            "4. Always use the apply_discounts tool to apply discounts, never do the math yourself."
            "5. if user does not specify a doscount tier then ask them to specify one of the following discount tiers: bronze, silver, gold."

            Answer the following question as best as you can using the following tools when needed: {tool_descriptions}

            User the following format to answer the question:

            Question: the input que4stion you must answer
            Thought: your thought process on how to answer the question, you can use this to reason about the question and plan your answer
            Action: the tool you want to use to answer the question, must be one of the following: {tool_names}
            Action Input: The input to the action, as comma seperated values
            Observation: the result of the action
            ... (this Thought/Action/Action Input/Observation can repeat as many times as needed)
            Thought: I know the final answer
            Final Answer: The final answer to the original input question

Begin!

Question: {question}
Thought:"""


pass

@traceable(name="Ollama chat", run_type="llm")
def ollama_chat_traced(model, messages, options):
    """A wrapper around ollama.chat that adds tracing and tool calling."""
    return ollama.chat(model=model, messages=messages, options=options)

@traceable(name="Ollama agent loop")
def run_agent(question: str):


    print(f"Initial question: {question}")
    print("=" * 60)

    prompt = react_propmpt.format(question=question, tool_descriptions=get_tool_descriptions(tools), tool_names=", ".join(tools.keys()))
    scratchpad = ""
    for i in range(1, MAX_ITERATIONS + 1):
        print(f"Iteration {i}:")
        full_prompt = prompt + scratchpad
        response = ollama_chat_traced(
            model=MODEL, 
            messages=[{"role": "system", "content": full_prompt}],
            options={"stop": ["\nObservation"], "temperature": 0}
        )
        ai_message = response.message.content
        print(f"Model response: {ai_message}")

        tool_calls = ai_message.tool_calls
        if not tool_calls:
            print("No more tool calls. Final answer:", ai_message.content)
            return ai_message.content
        
        tool_call = tool_calls[0]
        tool_name = tool_call.function.get("name")
        tool_args = tool_call.function.get("arguments", {})
        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            print(f"Tool {tool_name} not found. Skipping tool call.")
            raise ValueError(f"Tool {tool_name} not found")

        observation = tool_to_use(**tool_args)
        print(f"Observation from tool call: {observation}")
        messages.append(ai_message)
        messages.append({
            "role": "tool",
            "content": str(observation)
        })
        scratchpad += f"\nObservation: {observation}\n"
    print("Max iterations reached. Final answer:", messages[-1].content)
    return messages[-1].content
           

if __name__ == "__main__":
    question = "What is the price of a laptop after applying a gold discount?"
    result = run_agent(question) 
    print(f"Final answer: {result}")
