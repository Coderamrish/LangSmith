import streamlit as st

from ui_theme import inject_modern_css

st.set_page_config(
    page_title="LangGraph AI Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_modern_css()

pages = [
    st.Page("streamlit_rag_frontend.py", title="PDF RAG Assistant", icon="📄", default=True),
    st.Page("streamlit_frontend_mcp.py", title="MCP Agent", icon="🔌"),
    st.Page("streamlit_frontend_tool.py", title="Tool Agent", icon="🛠️"),
    st.Page("streamlit_frontend_database.py", title="SQLite Chat", icon="🗄️"),
    st.Page("streamlit_frontend_threading.py", title="Threaded Chat", icon="🧵"),
    st.Page("streamlit_frontend_streaming.py", title="Streaming Chat", icon="⚡"),
    st.Page("streamlit_frontend.py", title="Basic Chat", icon="✦"),
]

pg = st.navigation(pages, position="sidebar")

# Reset per-page chat state cleanly when switching between backends in the same tab
current_page = pg.title
if st.session_state.get("_active_hub_page") != current_page:
    st.session_state["_active_hub_page"] = current_page
    for key in ("message_history", "thread_id", "chat_threads", "ingested_docs"):
        st.session_state.pop(key, None)

pg.run()
