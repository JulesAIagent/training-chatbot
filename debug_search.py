from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()

# Initialize tool with the same settings as the agent
search_tool = TavilySearch(max_results=5, include_domains=["hlrs.de"])

query = "upcoming courses"
print(f"Searching for: '{query}' on hlrs.de...")

try:
    results = search_tool.invoke(query)
    print("\nSearch Results:")
    print(results)
except Exception as e:
    print(f"\nError: {e}")
