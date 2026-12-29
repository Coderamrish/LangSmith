import streamlit as st
from langchain_core.messages import HumanMessage

from langgraph_backend import chatbot
from ui_theme import (
    MODEL_NAME,
    clean_content,
    configure_page,
    render_hero,
    render_sidebar_brand,
    render_welcome_suggestions,
    tracing_badge,
)

CONFIG = {"configurable": {"thread_id": "thread-1"}}

configure_page("LangGraph Studio — Basic Chat", icon="✦")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# Sidebar
render_sidebar_brand("LangGraph AI", "Basic Memory Chat")
if st.sidebar.button("＋ New Session", use_container_width=True, type="primary"):
    st.session_state["message_history"] = []
    st.rerun()

st.sidebar.markdown(
    f"""
    <div class="ai-side-card">
        <strong>Model:</strong> {MODEL_NAME}<br>
        <strong>Memory:</strong> In-Memory Saver<br>
        <strong>Thread:</strong> <code>thread-1</code>
    </div>
    """,
    unsafe_allow_html=True,
)

# Header
render_hero(
    "LangGraph Chat",
    "Clean single-thread conversational assistant powered by Groq & LangGraph.",
    [(f"Groq · {MODEL_NAME}", "cyan"), ("InMemorySaver", ""), tracing_badge()],
)

pending_prompt = None
if not st.session_state["message_history"]:
    pending_prompt = render_welcome_suggestions(
        "What can I help you build today?",
        "Ask a question or pick a quick starter below.",
        [
            "Explain LangGraph state machines simply",
            "Write a clean Python FastAPI starter",
            "Compare RAG vs fine-tuning in a table",
            "Give me 5 productivity tips for developers",
        ],
        key_prefix="basic",
    )

# History
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Message LangGraph AI…") or pending_prompt

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            response = chatbot.invoke(
                {"messages": [HumanMessage(content=user_input)]}, config=CONFIG
            )
            ai_message = clean_content(response["messages"][-1].content)
        st.markdown(ai_message)

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )
    if pending_prompt:
        st.rerun()
