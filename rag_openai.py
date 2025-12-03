### 1. Import necessary libraries / modules / functions
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI
import pandas as pd
import numpy as np
import os


### 2. Environment Setup

# Load environment variables from .env file
load_dotenv()

#. Load openai api key
openai_api_key = os.getenv("OPENAI_API_KEY")

# Create object to use openai api
client = OpenAI(api_key=openai_api_key)


### 3. Data Preprocessing and Embedding

## 2-1. Data Preprocessing

# Set file path
file_path='manual.txt'

# Create empty list to store texts
texts = []

# Read specified file (data_file) and store in variable 'file'
with open(file_path, 'r', encoding="utf-8") as file:
    # Read file content as a single string
    full_text = file.read()
    # print(text)
    # Split by paragraph ('\n\n') to get each Q&A block
    qa_blocks = full_text.split('\n\n')
    # print(qa_blocks)
    # Process each Q&A block
    for block in qa_blocks:
        # Split question and answer of a single block by newline
        lines_in_block = block.split('\n')
        # print(lines_in_block)
        # print('-'*80)
        # Set variables to store question and answer to extract from current block and initialize values
        question = ""
        answer_lines = [] 
        for line in lines_in_block:
            # Check if current line starts with "Q:" (assuming manual.txt is translated to Q:/A:)
            # Adjusting logic to match English manual.txt format: "Q: ..." and "A: ..."
            if line.startswith("Q:"):
                # If starts with "Q:", remove prefix and strip whitespace from both ends, then store in question variable
                question = line.replace("Q:", "").strip()
            # Check if current line starts with "A:"
            elif line.startswith("A:"):
                # If starts with "A:", remove prefix and strip whitespace, then add to answer_lines list as first answer line
                answer_lines.append(line.replace("A:", "").strip())
            # If answer content is multiple lines, subsequent lines do not start with "Q:" or "A:"
            else:
                # Consider line as continuation of answer and add to answer_lines list
                if answer_lines: 
                    answer_lines.append(line.strip())

        # Execute only if both question and answer are extracted
        if question and answer_lines:
            # Combine multiple lines of answer back into a single string
            answer = "\n".join(answer_lines).strip()
            texts.append([question, answer])

# Check results
print(texts)

print('-'*80)

## 2-2. Convert preprocessed data to DataFrame

# Change column names to 'question' and 'answer'
df = pd.DataFrame(data=texts, columns=['question','answer'])
print(df)

print('-'*80)

## 2-3. Embedding for Customer Service Manual Text

# Download pre-trained model
model_name='paraphrase-multilingual-MiniLM-L12-v2'
model = SentenceTransformer(model_name)

# Generate text data to embed: Convert 'answer' column text to list
embedding_input_text = df.loc[:, 'answer'].to_list()

# Generate embedding vectors for each text
embeddings = []
for text in embedding_input_text:
    embedding = model.encode(text)
    embeddings.append(embedding)

print(f'Embedding result for the first customer service manual text: \n{embeddings[0][:10]}')

print('-'*80)

# Store embedding results: Add new column -> Value: Embedding vector
df.loc[:, 'embeddings'] = embeddings
print(f"DataFrame with embedding vectors added \n{df}")

print('-'*80)


### 3. Build RAG-based Q&A System

## 3-1. Create User Defined Function (1)

'''
### Function: Measure cosine similarity between user question and embedded customer service manual data
'''

def cos_sim(A, B):
    return np.dot(A, B) / (np.linalg.norm(A)*np.linalg.norm(B))


## 3-2. Create User Defined Function (2)

'''
### Function: Create context by comparing user question and embedded 'answer' column data
'''

def create_context(question, df):
    # Convert user question to embedding vector
    q_embedding = model.encode(question)

    # Measure cosine similarity between user question and embedded 'answer' column data
    scores=[]
    for embedding in df.loc[:, 'embeddings']:
        sim = cos_sim(q_embedding, embedding)
        scores.append(sim)

    # Create scores column --> Store cosine similarity measurement values
    df.loc[:, 'scores'] = scores

    # Create list to store context
    returns = []

    # Extract index with maximum cosine similarity value
    idx = df.loc[:, 'scores'].idxmax()

    # Extract 'answer' text of the corresponding index
    text = df.iloc[idx,1]
    returns.append(text)

    return returns


## 3-3. Create User Defined Function (3)

'''
### Function: Implement function to answer user question according to embedded customer service manual
'''

def question_answer(question, conversation_history):
    
    # Compare user question and customer service manual data, create context
    context = create_context(question,df)
    # print(context)
    # print('-'*80)

    # Create user prompt, clearly request LLM to know that context is the answer
    prompt = f"""You must answer the customer's question based on the given context information. The given context information is the answer to the customer's question.
    You can use the context as is to answer, or reconstruct the answer naturally based on the content of the context.
    When answering, do not use the expression 'Answer:', and if there is no information about the question in the context,
    please answer 'I am sorry, but I do not know about the inquiry.' \n\nContext: {context} \n\nQuestion: {question}:"""

    # Add user prompt to conversation history
    conversation_history.append({'role':'user','content':prompt})

    # Generate and extract answer
    try:
        # Generate answer from openai api
        response = client.chat.completions.create(
            model = 'gpt-4o-mini',
            messages = conversation_history,
            temperature = 0.7
        )
        # Extract answer from openai api and finish
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        # Print error message if error occurs
        print(f"Error occurred during API call: {e}")
        return "Sorry. An error occurred while processing the service."



### 4. Chatbot Interaction Implementation

print("Hello! This is a customer service chatbot. Please ask any questions. (Type 'exit' to quit)")

# Create list to store conversation history --> Start with system message --> Maintain during entire chatbot session
conversation_history=[{'role':'system', 'content':'You are a friendly online education platform employee. Please answer the customer\'s question politely.'}]

# Define and Run Chatbot Execution Loop
while True:
    # Store text input by user in user_prompt variable
    user_prompt = input("Question: ")

    # Set termination condition: Terminate if user input is exit
    if user_prompt=='exit':
        print("Terminating chatbot. Thank you for using our service.")
        break

    # Execute question_answer function, pass conversation history as argument
    # User question is added to conversation_history inside the function
    response = question_answer(user_prompt, conversation_history)

    # Display Chatbot Response
    print(f"Chatbot Response: \n{response}")

    # Add LLM's response to conversation history as 'assistant' role
    conversation_history.append({'role':'assistant','content':response})    