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


### 4. Define OpenAI API execution function
def get_completion(prompt):
    messages = [{"role": "system", "content": "You are a sentiment analysis expert for customer reviews."},
     {"role": "user", "content": prompt}]
    response = client.chat.completions.create(
        model='gpt-3.5-turbo',
        messages=messages,
        temperature=0.3,
    )
    return response.choices[0].message.content


### 5. Create Customer Review Text
customer_review = f"""
The pants have a high rise and my thighs are bursting out, so when I tuck in my top and stand still, the front looks a bit awkwardly wrinkled.
However, the fit is comfortable and even though they are bright pants, they don't look bloated, so I like them.
I hesitated a lot because I didn't have any cream jeans, but I'm satisfied with this purchase.
However, the leather patch on the waist is black, so I'm scared it might stain when washing, and the wrinkles at the hem are a bit excessive!
"""


### 6. Create User Prompt (1) and Execute

# Create user_prompt
user_prompt1 = f"""Analyze the text enclosed in triple backticks and present whether it is positive or negative in JSON format like the example.

Example Answer:
{{"Sentiment Analysis Result" : "Positive" or "Negative"}}

text: ```{customer_review}```
"""

# Execute openai api function
response1 = get_completion(user_prompt1)
print(response1)

print('-'*80)


### 7. Create User Prompt (2) and Execute

# Create prompt
user_prompt2 = f"""
Analyze the content of the following customer review to classify the sentiment as positive or negative, and extract key keywords that form the basis for the classification, presenting them in JSON format.

Customer Review:
{customer_review}

Output Format:
Strictly follow the JSON format below to generate the result.
{{
  "Sentiment Analysis Result": "Positive" or "Negative",
  "Judgment Basis Keywords": {{
    "Positive": ["Keyword1", "Keyword2", ...],
    "Negative": ["Keyword1", "Keyword2", ...]
  }}
}}
"""

# Execute openai api function
response2 = get_completion(user_prompt2)
print(response2)