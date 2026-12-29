import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_tool_backend import chatbot, retrieve_all_threads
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

configure_page("LangGraph Studio — Tool Agent", icon="🛠️")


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


def load_conversation(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    return state.values.get("messages", []) if state and state.values else []


if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])
active_tid = str(st.session_state["thread_id"])

# Sidebar
render_sidebar_brand("LangGraph Tools", "Search · Stocks · Calc")
if st.sidebar.button("＋ New Chat", use_container_width=True, type="primary"):
    reset_chat()
    st.rerun()

st.sidebar.markdown(
    """
    <div class="ai-side-card">
        <strong>Active Tools</strong><br>
        • DuckDuckGo Web Search<br>
        • Alpha Vantage Stock Quotes<br>
        • Precision Calculator
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="ai-side-label">My Conversations</div>', unsafe_allow_html=True)
for thread_id in st.session_state["chat_threads"][::-1]:
    label = thread_display_label(thread_id, load_conversation, active_tid)
    if st.sidebar.button(label, key=f"tool-thr-{thread_id}", use_container_width=True):
        st.session_state["thread_id"] = str(thread_id)
        st.session_state["message_history"] = extract_chat_messages(
            load_conversation(thread_id)
        )
        st.rerun()

# Header
render_hero(
    "Tool-Augmented AI Agent",
    "Ask for live web info, stock prices, or calculations — persisted to SQLite.",
    [
        (f"Groq · {MODEL_NAME}", "cyan"),
        ("3 Tools Active", "ok"),
        ("SQLite", ""),
        tracing_badge(),
    ],
)

pending_prompt = None
if not st.session_state["message_history"]:
    pending_prompt = render_welcome_suggestions(
        "What should the agent look up?",
        "It automatically picks the right tool and streams results live.",
        [
            "What is the latest stock price of AAPL?",
            "Calculate 482.5 * 19.2",
            "Search the web for latest LangGraph release",
            "Compare TSLA and AAPL current stock prices",
        ],
        key_prefix="tool",
    )

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask with live tools…") or pending_prompt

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
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if tool_name not in status_holder["tools"]:
                        status_holder["tools"].append(tool_name)
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"Running `{tool_name}`…", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"Running `{tool_name}`…",
                            state="running",
                            expanded=True,
                        )
                    status_holder["box"].write(f"Called **{tool_name}**")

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
