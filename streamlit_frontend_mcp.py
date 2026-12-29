import queue
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_mcp_backend import (
    chatbot,
    get_mcp_status,
    get_thread_messages,
    retrieve_all_threads,
    submit_async_task,
)
from ui_theme import (
    MODEL_NAME,
    configure_page,
    extract_chat_messages,
    render_hero,
    render_sidebar_brand,
    render_welcome_suggestions,
    thread_display_label,
    tracing_badge,
)

configure_page("LangGraph Studio — MCP Agent", icon="🔌")


def generate_thread_id() -> str:
    return str(uuid.uuid4())


def reset_chat() -> None:
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id: str) -> None:
    tid = str(thread_id)
    if tid not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(tid)


if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])
active_tid = str(st.session_state["thread_id"])
mcp_status = get_mcp_status()

# Sidebar
render_sidebar_brand("LangGraph MCP", "Model Context Protocol")
if st.sidebar.button("＋ New Chat", use_container_width=True, type="primary"):
    reset_chat()
    st.rerun()

st.sidebar.markdown('<div class="ai-side-label">MCP Servers</div>', unsafe_allow_html=True)
for server_name, info in mcp_status.items():
    dot = "🟢" if info["connected"] else "🟡"
    detail = f"{len(info['tools'])} tools" if info["connected"] else "offline"
    st.sidebar.markdown(
        f'<div class="ai-side-card">{dot} <strong>{server_name}</strong> · {detail}</div>',
        unsafe_allow_html=True,
    )

st.sidebar.markdown('<div class="ai-side-label">My Conversations</div>', unsafe_allow_html=True)
for thread_id in st.session_state["chat_threads"][::-1]:
    label = thread_display_label(thread_id, get_thread_messages, active_tid)
    if st.sidebar.button(label, key=f"mcp-thr-{thread_id}", use_container_width=True):
        st.session_state["thread_id"] = str(thread_id)
        st.session_state["message_history"] = extract_chat_messages(
            get_thread_messages(thread_id)
        )
        st.rerun()

# Header
connected_count = sum(1 for info in mcp_status.values() if info["connected"])
total_tools = sum(len(info["tools"]) for info in mcp_status.values())
render_hero(
    "LangGraph MCP Chatbot",
    "Async multi-server Model Context Protocol agent with local stdio math tools & remote MCP.",
    [
        (f"Groq · {MODEL_NAME}", "cyan"),
        (f"MCP: {connected_count}/{len(mcp_status)} servers · {total_tools} tools", "ok" if connected_count else "warn"),
        ("Async SQLite", ""),
        tracing_badge(),
    ],
)

pending_prompt = None
if not st.session_state["message_history"]:
    pending_prompt = render_welcome_suggestions(
        "Connected via Model Context Protocol",
        "Invoke local MCP math tools, search the web, or check live stocks.",
        [
            "Use the math tools to calculate 19 * 24 + 55",
            "Raise 2 to the power of 12",
            "What is the latest stock price of NVDA?",
            "What tools do you currently have access to?",
        ],
        key_prefix="mcp",
    )

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask the MCP agent…") or pending_prompt

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": active_tid},
        "metadata": {"thread_id": active_tid},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None, "tools": []}

        def ai_only_stream():
            event_queue: queue.Queue = queue.Queue()

            async def run_stream():
                try:
                    async for message_chunk, metadata in chatbot.astream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=CONFIG,
                        stream_mode="messages",
                    ):
                        event_queue.put((message_chunk, metadata))
                except Exception as exc:
                    event_queue.put(("error", exc))
                finally:
                    event_queue.put(None)

            submit_async_task(run_stream())

            while True:
                item = event_queue.get()
                if item is None:
                    break
                message_chunk, metadata = item
                if message_chunk == "error":
                    raise metadata

                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if tool_name not in status_holder["tools"]:
                        status_holder["tools"].append(tool_name)
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"Calling MCP tool `{tool_name}`…", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"Calling MCP tool `{tool_name}`…",
                            state="running",
                            expanded=True,
                        )
                    status_holder["box"].write(f"Invoked **{tool_name}**")

                elif isinstance(message_chunk, AIMessage) and message_chunk.content:
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            used = ", ".join(status_holder["tools"])
            status_holder["box"].update(
                label=f"Completed tools: {used}", state="complete", expanded=False
            )

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
    if pending_prompt:
        st.rerun()
