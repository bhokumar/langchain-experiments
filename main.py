from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()  # Load environment variables from .env file

def main():
    information = """
    Born into a wealthy family in Pretoria, South Africa, Musk emigrated in 1989 to Canada; he has Canadian citizenship since his mother was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California to pursue business ventures. In 1995, Musk co-founded the software company Zip2. Following its sale in 1999, he co-founded X.com, an online payment company that later merged to form PayPal, which was acquired by eBay in 2002. Musk also became an American citizen in 2002.
"""

    template = """
    Based on information {information}, porovide, please collect below information:
    1. Prepare a summary about person
    2. Provide 2 interesting facts about person
"""

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    # llm = ChatOllama(model="deepseek-r1:7b", temperature=0)

    prompt = PromptTemplate(input_variables=["information"], template=template)

    llm_chain = prompt | llm
    response = llm_chain.invoke({"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
