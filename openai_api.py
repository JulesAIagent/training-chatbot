### 1. Import necessary libraries / functions
import os
from dotenv import load_dotenv
from openai import OpenAI


### 2. Environment Setup 

# Load environment variables from .env file
load_dotenv()

# Load API Key
openai_api_key = os.getenv('OPENAI_API_KEY')


### 3. Call OpenAI API function -> Create client
client = OpenAI(api_key=openai_api_key)
# print(client)


### 4. Call Chat Completion API
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {'role':'system', 'content':'You are an AI assistant that provides friendly and accurate answers.'},
        {"role": "user", "content": "Please tell me about Large Language Models. The answer must not exceed 50 tokens."},
    ],
    max_tokens=200
)

print(f'Check Response : \n{response}')

print('-'*80)

### 5. Extract Generated Text
text= response.choices[0].message.content
print(text)