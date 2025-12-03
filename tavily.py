### 1. Import necessary functions
from dotenv import load_dotenv
from langchain_tavily import TavilySearch


### 2. Get API Key
load_dotenv()


### 3. Create Search Model
search_tool = TavilySearch(max_results=3)


### 4. Execute Search

# Create search query
query="Price of a bundle of roses at Yangjae Flower Market in 2025"

# Check result
results = search_tool.invoke(query)
print(results)
