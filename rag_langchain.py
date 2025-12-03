### 1. Import necessary functions
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


### 2. Environment Setup: Load OpenAI API Key
load_dotenv() 


### 3. Data Preprocessing and Embedding
 
## 3-1. Data Loading
"""
1. TextLoader Class
   1) One of the document loaders provided by LangChain
   2) Converts text files to Document data type
2. Document Data Type: 
   1) Text -> Text content (page_content) + Metadata (metadata)
   2) Basic data type of LangChain for text data  
3. load() Function
   1) Dedicated function of TextLoader class
   2) Reads the file specified by TextLoader with the specified encoding and converts it to Document data type
4. Replaces open() and read() functions of Python with statement
""" 

loader = TextLoader("manual.txt", encoding="utf-8")
documents = loader.load()


## 3-2. Text Splitting
"""
1. Split long documents into small chunks considering the input length limit that LLM can process at once
2. CharacterTextSplitter Class: Splits text using a specific string as a separator
3. Parameter Summary
   1) separator: Standard string for splitting, e.g., separator="\n\n", split by paragraph
   2) chunk_size: Maximum number of characters for each chunk
   3) chunk_overlap: Number of overlapping characters between adjacent chunks
4. split_documents() Function:
   1) Dedicated function of CharacterTextSplitter class
   2) Splits the input Document data type data according to the set criteria (separator, chunk_size, chunk_overlap)
"""
text_splitter = CharacterTextSplitter(separator="\n\n", chunk_size=200, chunk_overlap=0)
# Create split original document chunks
docs = text_splitter.split_documents(documents)
# print(docs)
# print('-'*80)


## 3-3. Embedding Model Setup
"""
1. HuggingFaceEmbeddings Class: Wraps SentenceTransformer model for use in LangChain
2. Parameter Summary
   1) model_name: Specify the name of the pre-trained model
   2) model_kwargs: Specify the device to load the embedding model and perform operations 
   3) encode_kwargs
      - Settings applied when generating embedding vectors using the encode() function 
      - normalize_embeddings: Specify whether to normalize the length of the entire embedding vector to 1, useful for cosine similarity calculation, contributes to performance improvement 
"""

model_name = "paraphrase-multilingual-MiniLM-L12-v2"
model_kwargs = {'device': 'cpu'} 
encode_kwargs = {'normalize_embeddings': True} 
embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)



### 4. Vector Store Construction and RAG System Configuration 

## 4-1. Create VectorStore and Retriever
"""
# 1. FAISS (Facebook AI Similarity Search): Library providing functions to efficiently store and search embedded vectors
# 2. from_documents() Function
     - Uses docs (split document chunks) and embeddings (embedding model), embeds each doc and stores it in memory -> Result: VectorStore
     - Replaces DataFrame creation, embedding vector creation and storage parts of rag_openai.py
# 3. as_retriever() Function 
     - Inputs user question through invoke function after chain configuration
     - When receiving a user question, performs the role of finding the docs most similar to the user's question among docs stored in the vector store 
     - Performs the core functions of cos_sim() function and create_context() function of rag_openai.py   
     - search_kwargs={'k': 1} -> Set to retrieve only 1 document with the highest similarity to the user question   
"""

vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={'k': 1})


## 4-2. Define Prompt Template

"""
1. ChatPromptTemplate Class: Systematically manages message composition according to roles (system, user, ai)
2. from_template() Function
   1) Dedicated function of ChatPromptTemplate class
   2) Automatically generates human (user) message when a single string template is input
3. template (variable)
   1) Actual content of the prompt to be delivered to LLM
   2) Applies format string (str.format()) method, not f-string method
   3) Generates and inputs necessary values into placeholders after chain configuration
   4) {context}: Placeholder where retrieved related document content will be inserted
   5) {question}: Placeholder where user's question will be inserted
"""

template = """
You are a friendly online education platform employee. Please answer the customer's question politely based on the given context information.
The given context information is the answer to the customer's question. You can use the context as is to answer, or
reconstruct the answer naturally based on the content of the context.
When answering, do not use the expression 'Answer:', and if there is no information about the question in the context,
please answer 'I am sorry, but I do not know about the inquiry.'

Context:
{context}

Question:
{question}
"""
prompt = ChatPromptTemplate.from_template(template)


## 4-3. LLM Model Setup

# Specify OpenAI's chatbot model using LangChain's ChatOpenAI class
llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)


## 4-4. Configure RAG Chain (Using LangChain Expression Language, LCEL)
"""
1. Using LangChain Expression Language (LCEL)
   1) LCEL provides an intuitive way to connect each component using the pipe (|) operator
   2) Connects the entire flow of the RAG system (Search -> Prompt Configuration -> LLM Call -> Result Parsing) into a single pipeline using LCEL
2. {"context": retriever, "question": RunnablePassthrough()}: First step of the chain, create input dictionary
   1) retriever: When a user question comes in through the invoke function, the retriever searches for documents related to the question and assigns them to the context key -> passed to prompt  
   2) RunnablePassthrough() Function: When a user question comes in through the invoke function, assigns the user question to the question key without change -> passed to prompt 
3. prompt: Injects the context and question prepared in the previous step into the prompt template to configure a prompt that the LLM can understand
4. llm: Calls the llm (gpt-4o-mini) with the configured prompt to generate an answer
5. StrOutputParser(): Since the LLM's response is returned in a complex form, parses (converts) it into a simple string that humans can read

"""

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)



### 5. Chatbot Interaction Implementation  

# Define and Run Chatbot Execution Loop
print("Hello! This is a customer service chatbot. Please ask any questions. (Type 'exit' to quit)")
while True:
    try:
        user_question = input("Question: ")
        if user_question.lower() == 'exit':
            print("Terminating chatbot. Thank you for using our service.")
            break
        
        # Call rag_chain.invoke() to generate an answer to the user question
        # Internally, the chain uses the retriever to find similar documents, inserts them into the prompt, calls the LLM, and returns the result string.
        response = rag_chain.invoke(user_question)
        # Display Chatbot Response
        print(f"Chatbot Response: \n{response}")
        
    except Exception as e:
        print(f"An error occurred: {e}")