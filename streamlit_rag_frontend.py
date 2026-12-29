import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langraph_rag_backend import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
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

configure_page("LangGraph Studio — PDF RAG Assistant", icon="📄")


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

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
threads = st.session_state["chat_threads"][::-1]
selected_thread = None

# ============================ Sidebar ============================
render_sidebar_brand("LangGraph RAG", "PDF · Search · Tools")

if st.sidebar.button("＋ New Chat", use_container_width=True, type="primary"):
    reset_chat()
    st.rerun()

st.sidebar.markdown('<div class="ai-side-label">Knowledge Base</div>', unsafe_allow_html=True)
if thread_docs:
    latest_doc = list(thread_docs.values())[-1]
    st.sidebar.markdown(
        f"""
        <div class="ai-side-card">
            📄 <strong>{latest_doc.get('filename')}</strong><br>
            {latest_doc.get('documents')} pages · {latest_doc.get('chunks')} chunks indexed
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.sidebar.info("No PDF indexed for this thread yet.")

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for this chat", type=["pdf"])
if uploaded_pdf:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.caption(f"✓ `{uploaded_pdf.name}` already indexed.")
    else:
        with st.sidebar.status("Indexing PDF with FastEmbed…", expanded=True) as status_box:
            summary = ingest_pdf(
                uploaded_pdf.getvalue(),
                thread_id=thread_key,
                filename=uploaded_pdf.name,
            )
            thread_docs[uploaded_pdf.name] = summary
            status_box.update(label="PDF indexed & ready", state="complete", expanded=False)
            st.rerun()

st.sidebar.markdown('<div class="ai-side-label">Past Conversations</div>', unsafe_allow_html=True)
if not threads:
    st.sidebar.caption("No past conversations yet.")
else:
    for thread_id in threads:
        label = thread_display_label(thread_id, load_conversation, thread_key)
        if st.sidebar.button(label, key=f"side-thread-{thread_id}", use_container_width=True):
            selected_thread = str(thread_id)

# ============================ Main Layout ========================
doc_badge = (
    (f"PDF: {list(thread_docs.values())[-1].get('filename')}", "ok")
    if thread_docs
    else ("No PDF uploaded", "warn")
)
render_hero(
    "Multi-Utility RAG Chatbot",
    "Chat with uploaded PDFs using local FastEmbed + FAISS alongside live web search, stocks & calculator.",
    [(f"Groq · {MODEL_NAME}", "cyan"), ("FastEmbed + FAISS", ""), doc_badge, tracing_badge()],
)

pending_prompt = None
if not st.session_state["message_history"]:
    pending_prompt = render_welcome_suggestions(
        "Ask your PDF or run live tools",
        "Upload a document in the sidebar to ground answers, or jump right in.",
        [
            "Summarize the key ideas from my uploaded PDF",
            "Find the main definitions inside the document",
            "What is the latest stock price of MSFT?",
            "Search for top LangGraph best practices",
        ],
        key_prefix="rag",
    )

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask about your document or use tools…") or pending_prompt

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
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
                            f"Using `{tool_name}`…", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"Using `{tool_name}`…",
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

    doc_meta = thread_document_metadata(thread_key)
    if doc_meta:
        st.caption(
            f"Source document: {doc_meta.get('filename')} "
            f"({doc_meta.get('documents')} pages · {doc_meta.get('chunks')} chunks)"
        )
    if pending_prompt:
        st.rerun()

if selected_thread:
    st.session_state["thread_id"] = selected_thread
    st.session_state["message_history"] = extract_chat_messages(
        load_conversation(selected_thread)
    )
    st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
    st.rerun()
