from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_groq import ChatGroq
import requests

load_dotenv()

search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city: str) -> dict:
    """Fetches the current weather data for a given city using Open-Meteo (no API key required)."""
    geo_resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
        timeout=10,
    )
    geo_resp.raise_for_status()
    results = geo_resp.json().get("results")
    if not results:
        return {"error": f"City not found: {city}"}

    place = results[0]
    weather_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        },
        timeout=10,
    )
    weather_resp.raise_for_status()
    data = weather_resp.json()
    return {
        "city": place.get("name", city),
        "country": place.get("country", ""),
        "current": data.get("current", {}),
        "units": data.get("current_units", {}),
    }

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# Step 2: Define the tool-calling agent prompt (avoids Hub 403 and text-ReAct tool-call conflict on gpt-oss models)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use the available tools to answer accurately."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Step 3: Create the tool-calling agent
tools = [search_tool, get_weather_data]
agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=prompt,
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=5,
)

# What is the release date of Dhadak 2?
# What is the current temp of gurgaon
# Identify the birthplace city of Kalpana Chawla (search) and give its current temperature.

# Step 5: Invoke
response = agent_executor.invoke({"input": "What is the current temp of Kolkata"})
print(response)

print(response['output'])