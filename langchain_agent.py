### 1. Import necessary libraries / functions
import warnings
warnings.filterwarnings("ignore")

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, SystemMessage

# RAG imports

from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import Tool

def create_retriever_tool(retriever, name, description):
    def retrieve(query: str):
        docs = retriever.invoke(query)
        return "\n\n".join([d.page_content for d in docs])
    
    return Tool(
        name=name,
        description=description,
        func=retrieve
    )


### 2. Environment Setup
load_dotenv()


### 3. Create LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",  
    temperature=0,
)


### 4. Define Search Tools
search_tool = TavilySearch(max_results=3, include_domains=["hlrs.de"])
search_tool.name = "hlrs_training_search"
search_tool.description = "Search for HLRS training courses, upcoming events, and HPC training information on hlrs.de. Use this tool whenever the user asks about courses, training, or events."


### 5. Define Python Execution Tool for Calculation
@tool
def python_calculator(code: str) -> str:
    """
    Executes the given Python code and returns the result.
    Use this for simple mathematical calculations or code execution.    
    """
    try:        
        return str(eval(code))
    except Exception as e:
        return f"Error: {e}"


### 6. Define RAG Tool (Customer Service Manual)

# Load and process manual.json
import json
from langchain_core.documents import Document

with open("manual.json", "r", encoding="utf-8") as f:
    manual_data = json.load(f)

documents = []
for item in manual_data:
    content = f"Q: {item['question']}\nA: {item['answer']}"
    documents.append(Document(page_content=content, metadata={"source": "manual.json"}))

text_splitter = CharacterTextSplitter(separator="\n\n", chunk_size=1000, chunk_overlap=0)
docs = text_splitter.split_documents(documents)

# Embeddings
# Embeddings
embeddings = OpenAIEmbeddings()

# Vector Store
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={'k': 3})

# Create Tool
retriever_tool = create_retriever_tool(
    retriever,
    "hlrs_training_manual_tool",
    "Search for information in the HLRS training manual to answer inquiries related to HLRS courses. Use this for questions about refund policies, payment methods, course formats, SSH access, etc."
)


### 7. Create Tool List
tools = [search_tool, python_calculator, retriever_tool]


### 8. Create Agent (LangGraph)
# Using create_react_agent which replaces AgentExecutor in newer versions

agent_executor = create_react_agent(llm, tools)


### 9. Run Agent

### 9. Run Agent

print("Chatbot initialized. Type 'exit' or 'quit' to stop.")
print("-" * 50)

system_message = """You are a helpful assistant.
When providing information about courses or events, ALWAYS format the output clearly with 'Course Name', 'Date', and 'Location'.
If you find a course name but are missing the date or location, you MUST perform a follow-up search specifically for that course's schedule before answering.
Only state 'Not specified' if you cannot find the information after a dedicated search for that specific course.
"""

while True:
    try:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        
        # Stream the result to see intermediate steps
        messages = [SystemMessage(content=system_message), HumanMessage(content=user_input)]
        for chunk in agent_executor.stream({"messages": messages}):
            if "actions" in chunk:
                for action in chunk["actions"]:
                    print(f"Thinking... (Calling tool: {action.tool})")
            elif "steps" in chunk:
                for step in chunk["steps"]:
                    print(f"Tool Output: {step.action.tool} completed.")
            elif "messages" in chunk:
                # Final response usually comes in messages
                pass

        # Get final response
        result = agent_executor.invoke({"messages": messages})
        print(f"Bot: {result['messages'][-1].content}")
    except Exception as e:
        print(f"An error occurred: {e}")
