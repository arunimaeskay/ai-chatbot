from dotenv import load_dotenv
load_dotenv()

import os
import warnings

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AIMessage

warnings.filterwarnings("ignore")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

def get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider):
    # make sure query is always a string
    if isinstance(query, list):
        query = query[-1] if query else ""

    # choose model
    if provider == "Groq":
        llm = ChatGroq(model=llm_id)
    elif provider == "OpenAI":
        if not OPENAI_API_KEY:
            # this will bubble up to FastAPI and you'll see it
            raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")
        llm = ChatOpenAI(model=llm_id)
    elif provider == "OpenRouter":
        llm = ChatOpenAI(
            model=llm_id,
            api_key=OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1",
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    tools = [TavilySearchResults(max_results=2)] if allow_search else []

    # build agent
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
    )

    # LangGraph expects a *list* of messages; we pass just the user text
    state = {"messages": [query]}

    try:
        response = agent.invoke(state)
    except Exception as e:
        # super important: surface the real error to frontend
        print("LLM provider error:", repr(e))
        return f"[LLM ERROR] {e}"

    messages = response.get("messages", [])
    ai_messages = [m.content for m in messages if isinstance(m, AIMessage)]
    return ai_messages[-1] if ai_messages else ""
