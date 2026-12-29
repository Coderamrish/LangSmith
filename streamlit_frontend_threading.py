import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from langgraph_tool_backend import chatbot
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

configure_page("LangGraph Studio — Threaded Chat", icon="🧵")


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
    st.session_state["chat_threads"] = []

add_thread(st.session_state["thread_id"])
active_tid = str(st.session_state["thread_id"])

# Sidebar
render_sidebar_brand("LangGraph AI", "Multi-Thread Workspace")
if st.sidebar.button("＋ New Chat", use_container_width=True, type="primary"):
    reset_chat()
    st.rerun()

st.sidebar.markdown('<div class="ai-side-label">Conversations</div>', unsafe_allow_html=True)
for thread_id in st.session_state["chat_threads"][::-1]:
    label = thread_display_label(thread_id, load_conversation, active_tid)
    if st.sidebar.button(label, key=f"thr-{thread_id}", use_container_width=True):
        st.session_state["thread_id"] = str(thread_id)
        st.session_state["message_history"] = extract_chat_messages(
            load_conversation(thread_id)
        )
        st.rerun()

# Header
render_hero(
    "Threaded AI Chat",
    "Switch seamlessly between independent conversations with streaming & tool support.",
    [(f"Groq · {MODEL_NAME}", "cyan"), (f"Thread {active_tid[:8]}", ""), tracing_badge()],
)

pending_prompt = None
if not st.session_state["message_history"]:
    pending_prompt = render_welcome_suggestions(
        "Start a new conversation thread",
        "Each thread keeps its own isolated memory and context.",
        [
            "Brainstorm 3 weekend AI project ideas",
            "Calculate (145 * 28) / 4",
            "Summarize the transformer architecture",
            "Latest stock price of AAPL",
        ],
        key_prefix="thread",
    )

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Message this thread…") or pending_prompt

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {"configurable": {"thread_id": active_tid}}

    with st.chat_message("assistant"):
        def ai_only_stream():
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, AIMessage) and message_chunk.content:
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
    if pending_prompt:
        st.rerun()
