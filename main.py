import os
from operator import itemgetter
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()  # Load environment variables from .env file

def format_docs(docs):
    """Format retrieved documents for inclusion in the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

def retrieve_chain_without_lcell(question: str, retriever, prompt_template, llm):
    """A simple retrieval chain that does not use an LCEll."""
    retrieved_docs = retriever.get_relevant_documents(question)
    context = format_docs(retrieved_docs)
    prompt = prompt_template.format_prompt(context=context, question=question)
    response = llm.invoke([HumanMessage(content=prompt.to_string())])
    return response.content

def create_retrieval_chain_with_lcell(retriever, prompt_template, llm):
    """Create a retrieval chain that uses an LCEll to manage the retrieval and generation steps."""
    retrievel_chain = (
       RunnablePassthrough.assign(
           context=itemgetter("question") | retriever | format_docs
       )
       |prompt_template
       | llm
       | StrOutputParser()
    )
    return retrievel_chain


if __name__ == "__main__":
    print("This is the main script. You can use it to run your application.")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1536)
    llm = ChatOpenAI(model="gpt-5", temperature=0)

    vector_store = PineconeVectorStore(
        embedding=embeddings,
        index_name=os.getenv("INDEX_NAME")
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    prompt_template = ChatPromptTemplate.from_template(
        """Answer the question based on only on the following context:
    
    {context}

    Question: {question}

    Provide a detailed answer:"""
    )

    question = "What is pinecone and how does it work?"
    
    chain_with_lcell = create_retrieval_chain_with_lcell(retriever, prompt_template, llm)

    result_with_lcel = chain_with_lcell.invoke({"question": question})
    print("Result with LCEll:")
    print(result_with_lcel)