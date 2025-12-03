### 1. Import necessary modules / functions
import os 
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI 
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.tools import QueryEngineTool, ToolMetadata


### 2. Environment Setup 

# Load .env file
load_dotenv()

# Load openai api key
openai_api_key = os.getenv("OPENAI_API_KEY")


### 3. Embedding Model Setup 

# Define SentenceTransformer model name to use
model_name = 'paraphrase-multilingual-MiniLM-L12-v2'

# Create embedding model using HuggingFaceEmbedding
embed_model = HuggingFaceEmbedding(
    model_name=model_name,
    device="cpu"
)

# Register embedding model to Settings
Settings.embed_model = embed_model
print(f"Embedding model set to '{Settings.embed_model.model_name}'.")


### 4. LLM Model Setup 

# # Create LLM
llm = OpenAI(
    model='gpt-4o-mini',
    request_timeout=120.0,
    temperature=0.7,
    api_key=openai_api_key
) 

# Register LLM model to Settings
Settings.llm = llm
print(f"LLM set to OpenAI's '{Settings.llm.model}' model.")


### 5. Load Customer Service Manual File and Create Document Object

# Use txt file
documents = SimpleDirectoryReader(
    input_files=["manual.txt"]
).load_data()

print(f"Number of loaded documents: {len(documents)}")
print(f"Content of the first document: \n{documents[0]}")


### 6. Build Vector Data based on Customer Service Manual File

# Set Text Splitter (Node Parser)
Settings.text_splitter = SentenceSplitter(chunk_size=100, chunk_overlap=10)

# Create vector index from documents using VectorStoreIndex
index = VectorStoreIndex.from_documents(documents)


### 7. Create Query Engine and Query Engine Tool

# Create query engine
query_engine = index.as_query_engine(similarity_top_k=3)

# Create query engine tool
query_engine_tools = [
    QueryEngineTool(
        query_engine=query_engine,
        metadata=ToolMetadata(
            name="customer_service_manual_tool",
            description="A tool to search for information in the customer service manual to answer inquiries related to online coding learning. Use for questions related to refund policies, payment methods, course periods, etc."
        )
    )
]


### 8. Create OpenAIAgent 

# Define system prompt with clear instructions
react_system_prompt = """
You are an AI assistant acting as a customer service manager for an online education platform.
Your mission is to answer customer questions accurately and kindly in English using the 'customer_service_manual_tool'.

## Important Action Guidelines ##
1. Information Search: Identify the intent of the customer's question, and if necessary information is needed, strictly use 'customer_service_manual_tool' to search the manual.
2. Answer Generation: Never expose the searched information (Observation) as is. Reconstruct it into complete and natural English sentences based on the information, answering as if a real manager is responding.
3. Active Conversation: If the searched information is insufficient or the customer's question is ambiguous, ask the customer additional questions to lead the conversation.
   (Example) "Yes, customer. I can guide you on the refund policy. Are you curious about the refund details or the menu?"

Now, start answering the customer's question.
"""

agent = OpenAIAgent.from_tools(tools=query_engine_tools,
                               llm=llm,
                               verbose=True,
                               system_prompt=react_system_prompt )



### 9. Define and Run Chatbot Execution Loop
print("Hello! This is a customer service chatbot. Please ask any questions. (Type 'exit' to quit)")
while True:
    try:
        user_question = input("Question: ")
        if user_question.lower() == 'exit':
            print("Terminating chatbot. Thank you for using our service.")
            break
        
        # Call agent.chat(query) to generate an answer to the user question        
        response = response = agent.chat(user_question)
        # Display Chatbot Response
        print(f"Chatbot Response: \n{response}")
        
    except Exception as e:
        print(f"An error occurred: {e}")