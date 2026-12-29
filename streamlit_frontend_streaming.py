import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from langgraph_backend import chatbot
from ui_theme import (
    MODEL_NAME,
    configure_page,
    render_hero,
    render_sidebar_brand,
    render_welcome_suggestions,
    tracing_badge,
)

CONFIG = {"configurable": {"thread_id": "thread-1"}}

configure_page("LangGraph Studio — Streaming Chat", icon="⚡")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

render_sidebar_brand("LangGraph AI", "Live Token Streaming")
if st.sidebar.button("＋ Clear Chat", use_container_width=True, type="primary"):
    st.session_state["message_history"] = []
    st.rerun()

st.sidebar.markdown(
    f"""
    <div class="ai-side-card">
        <strong>Model:</strong> {MODEL_NAME}<br>
        <strong>Mode:</strong> Real-time streaming<br>
        <strong>Memory:</strong> In-Memory Saver
    </div>
    """,
    unsafe_allow_html=True,
)

render_hero(
    "Streaming Chat",
    "Token-by-token responses powered by Groq's ultra-fast inference and LangGraph.",
    [(f"Groq · {MODEL_NAME}", "cyan"), ("Live Stream", "ok"), tracing_badge()],
)

pending_prompt = None
if not st.session_state["message_history"]:
    pending_prompt = render_welcome_suggestions(
        "Watch tokens stream in real time",
        "Try one of these prompts to test streaming speed.",
        [
            "Explain quantum computing like I'm 12",
            "Write a haiku about debugging at midnight",
            "List 5 essential LangChain concepts",
            "Draft a crisp project README outline",
        ],
        key_prefix="stream",
    )

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Message LangGraph AI…") or pending_prompt

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        def token_stream():
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, AIMessage) and message_chunk.content:
                    yield message_chunk.content

        ai_message = st.write_stream(token_stream())

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
    if pending_prompt:
        st.rerun()
