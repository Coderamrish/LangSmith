import asyncio
import os
import sys
import threading
from pathlib import Path
from typing import Annotated, TypedDict

import aiosqlite
import requests
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool, tool
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

# Dedicated async loop for backend tasks
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop."""
    return _submit_async(coro)


# -------------------
# 1. LLM
# -------------------
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# -------------------
# 2. Tools (Built-in + Local & Remote MCP)
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given ticker symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage.
    """
    api_key = os.getenv("ALPHAVANTAGE_API_KEY", "C9PE94QUEW9VWGFM")
    try:
        r = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
            timeout=10,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": f"Failed to fetch stock price for '{symbol}': {e}"}


_LOCAL_MATH_SERVER = str(Path(__file__).with_name("mcp_math_server.py"))

_MCP_SERVERS = {
    "arith": {
        "transport": "stdio",
        "command": sys.executable,
        "args": [_LOCAL_MATH_SERVER],
    },
    "expense": {
        "transport": "streamable_http",
        "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
    },
}

MCP_SERVER_STATUS: dict[str, dict] = {}


async def _load_single_server(name: str, cfg: dict) -> list[BaseTool]:
    single_client = MultiServerMCPClient({name: cfg})
    return await asyncio.wait_for(single_client.get_tools(), timeout=15)


def load_mcp_tools() -> list[BaseTool]:
    loaded: list[BaseTool] = []
    for name, cfg in _MCP_SERVERS.items():
        try:
            server_tools = run_async(_load_single_server(name, cfg))
            loaded.extend(server_tools)
            MCP_SERVER_STATUS[name] = {
                "connected": True,
                "tools": [t.name for t in server_tools],
                "error": None,
            }
        except Exception as exc:
            MCP_SERVER_STATUS[name] = {
                "connected": False,
                "tools": [],
                "error": str(exc),
            }
    return loaded


def get_mcp_status() -> dict[str, dict]:
    return MCP_SERVER_STATUS


mcp_tools = load_mcp_tools()

tools = [search_tool, get_stock_price, *mcp_tools]
llm_with_tools = llm.bind_tools(tools) if tools else llm


# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 4. Nodes
# -------------------
async def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools) if tools else None


# -------------------
# 5. Checkpointer
# -------------------
async def _init_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db", timeout=30.0)
    await conn.execute("PRAGMA journal_mode=WAL;")
    await conn.execute("PRAGMA busy_timeout=30000;")
    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)


# -------------------
# 7. Helpers
# -------------------
async def _alist_threads() -> list[str]:
    all_threads: list[str] = []
    seen: set[str] = set()
    async for checkpoint in checkpointer.alist(None):
        tid = str(checkpoint.config["configurable"]["thread_id"])
        if tid not in seen:
            seen.add(tid)
            all_threads.append(tid)
    return all_threads


def retrieve_all_threads() -> list[str]:
    return run_async(_alist_threads())


def get_thread_messages(thread_id: str) -> list[BaseMessage]:
    """Safely load persisted messages from the async SQLite checkpointer."""
    async def _aget():
        state = await chatbot.aget_state(
            config={"configurable": {"thread_id": str(thread_id)}}
        )
        return state.values.get("messages", []) if state and state.values else []

    return run_async(_aget())
