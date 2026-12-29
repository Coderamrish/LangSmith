from __future__ import annotations

import html
import os
from typing import Callable, Iterable, Sequence

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

MODEL_NAME = "openai/gpt-oss-20b"


def configure_page(title: str, icon: str = "✦") -> None:
    """Apply consistent page config and modern dark AI styling (safe inside multi-page hub)."""
    try:
        st.set_page_config(
            page_title=title,
            page_icon=icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except st.errors.StreamlitAPIException:
        pass
    inject_modern_css()


def inject_modern_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --bg-main: #090b12;
            --bg-surface: rgba(16, 21, 34, 0.82);
            --bg-elevated: rgba(23, 30, 48, 0.88);
            --border-subtle: rgba(148, 163, 184, 0.14);
            --border-accent: rgba(124, 92, 255, 0.45);
            --text-primary: #eef2ff;
            --text-secondary: #98a2b8;
            --accent-1: #7c5cff;
            --accent-2: #22d3ee;
            --accent-3: #34d399;
            --accent-warn: #fbbf24;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        code, pre {
            font-family: 'JetBrains Mono', monospace !important;
        }

        .stApp {
            background:
                radial-gradient(900px 420px at 18% -6%, rgba(124, 92, 255, 0.18), transparent 60%),
                radial-gradient(760px 380px at 88% 2%, rgba(34, 211, 238, 0.13), transparent 55%),
                radial-gradient(640px 420px at 50% 100%, rgba(52, 211, 153, 0.06), transparent 60%),
                var(--bg-main);
            color: var(--text-primary);
        }

        /* Reduce header chrome */
        header[data-testid="stHeader"] {
            background: rgba(9, 11, 18, 0.6);
            backdrop-filter: blur(12px);
        }
        #MainMenu, footer {
            visibility: hidden;
        }

        /* Main container spacing */
        .block-container {
            max-width: 980px;
            padding-top: 2rem;
            padding-bottom: 5.5rem;
        }

        /* Sidebar glass look */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(13, 17, 29, 0.96) 0%, rgba(9, 11, 18, 0.98) 100%);
            border-right: 1px solid var(--border-subtle);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }

        /* Sidebar brand */
        .ai-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 0.9rem;
        }
        .ai-brand-icon {
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1rem;
            font-weight: 800;
            color: #ffffff;
            box-shadow: 0 6px 20px rgba(124, 92, 255, 0.35);
            flex-shrink: 0;
        }
        .ai-brand-text {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .ai-brand-sub {
            font-size: 0.72rem;
            color: var(--text-secondary);
            margin-top: 1px;
        }

        /* Hero bar */
        .ai-hero {
            background: linear-gradient(135deg, rgba(18, 24, 42, 0.88), rgba(14, 19, 34, 0.72));
            border: 1px solid var(--border-subtle);
            border-radius: 20px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            backdrop-filter: blur(14px);
            box-shadow: 0 10px 35px rgba(0, 0, 0, 0.28);
        }
        .ai-hero-title {
            font-size: 1.6rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin: 0;
            background: linear-gradient(95deg, #ffffff 0%, #c4b5fd 48%, #67e8f9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            line-height: 1.25;
        }
        .ai-hero-sub {
            color: var(--text-secondary);
            font-size: 0.9rem;
            margin: 0.35rem 0 0 0;
        }

        /* Status pill badges */
        .ai-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.85rem;
        }
        .ai-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: rgba(124, 92, 255, 0.13);
            color: #d8ccff;
            border: 1px solid rgba(124, 92, 255, 0.28);
            letter-spacing: 0.01em;
        }
        .ai-badge.ok {
            background: rgba(52, 211, 153, 0.12);
            color: #a7f3d0;
            border-color: rgba(52, 211, 153, 0.3);
        }
        .ai-badge.cyan {
            background: rgba(34, 211, 238, 0.11);
            color: #a5f3fc;
            border-color: rgba(34, 211, 238, 0.28);
        }
        .ai-badge.warn {
            background: rgba(251, 191, 36, 0.12);
            color: #fde68a;
            border-color: rgba(251, 191, 36, 0.3);
        }
        .ai-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: currentColor;
            display: inline-block;
        }

        /* Empty-state welcome */
        .ai-empty {
            text-align: center;
            padding: 2.2rem 1rem 1.2rem 1rem;
        }
        .ai-empty-title {
            font-size: 1.9rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin: 0;
            background: linear-gradient(95deg, #f8fafc 0%, #a78bfa 50%, #22d3ee 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .ai-empty-sub {
            color: var(--text-secondary);
            font-size: 0.96rem;
            margin-top: 0.5rem;
        }

        /* Chat bubbles */
        [data-testid="stChatMessage"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.7rem;
            backdrop-filter: blur(10px);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background: linear-gradient(135deg, rgba(124, 92, 255, 0.16), rgba(34, 211, 238, 0.08));
            border-color: rgba(124, 92, 255, 0.32);
        }

        /* Buttons */
        .stButton > button {
            border-radius: 12px;
            border: 1px solid var(--border-subtle);
            background: var(--bg-elevated);
            color: var(--text-primary);
            font-weight: 500;
            font-size: 0.85rem;
            padding: 0.52rem 0.85rem;
            transition: all 0.16s ease;
        }
        .stButton > button:hover {
            border-color: var(--border-accent);
            background: rgba(124, 92, 255, 0.18);
            color: #ffffff;
            transform: translateY(-1px);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #7c5cff, #4f46e5);
            border: none;
            color: #ffffff;
            font-weight: 600;
            box-shadow: 0 6px 20px rgba(124, 92, 255, 0.3);
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
            box-shadow: 0 8px 24px rgba(124, 92, 255, 0.42);
        }

        /* Chat input bar */
        [data-testid="stChatInput"] {
            background: rgba(12, 16, 28, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 16px;
            backdrop-filter: blur(14px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: var(--accent-1);
            box-shadow: 0 0 0 3px rgba(124, 92, 255, 0.22), 0 10px 30px rgba(0, 0, 0, 0.35);
        }

        /* Sidebar section label */
        .ai-side-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-secondary);
            margin: 1rem 0 0.45rem 0;
        }
        .ai-side-card {
            background: rgba(23, 30, 48, 0.65);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.65rem 0.8rem;
            font-size: 0.8rem;
            color: var(--text-secondary);
            margin-top: 0.5rem;
        }
        .ai-side-card strong {
            color: var(--text-primary);
        }

        /* Status expander */
        [data-testid="stStatusWidget"] {
            background: rgba(20, 27, 45, 0.9);
            border: 1px solid rgba(34, 211, 238, 0.26);
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand(name: str, subtitle: str) -> None:
    st.sidebar.markdown(
        f"""
        <div class="ai-brand">
            <div class="ai-brand-icon">✦</div>
            <div>
                <div class="ai-brand-text">{html.escape(name)}</div>
                <div class="ai-brand-sub">{html.escape(subtitle)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(
    title: str,
    subtitle: str,
    badges: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Render a sleek top hero banner. Each badge is (label, variant) where variant is '', 'ok', 'cyan', or 'warn'."""
    badge_html = ""
    if badges:
        items = "".join(
            f'<span class="ai-badge {html.escape(variant)}">'
            f'<span class="ai-dot"></span>{html.escape(label)}</span>'
            for label, variant in badges
        )
        badge_html = f'<div class="ai-badges">{items}</div>'

    st.markdown(
        f"""
        <div class="ai-hero">
            <h1 class="ai-hero-title">{html.escape(title)}</h1>
            <p class="ai-hero-sub">{html.escape(subtitle)}</p>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_suggestions(
    title: str,
    subtitle: str,
    suggestions: Sequence[str],
    key_prefix: str = "sug",
) -> str | None:
    """Render empty-state welcome hero with clickable starter prompt buttons."""
    st.markdown(
        f"""
        <div class="ai-empty">
            <div class="ai-empty-title">{html.escape(title)}</div>
            <div class="ai-empty-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    clicked = None
    for idx, prompt in enumerate(suggestions):
        with cols[idx % 2]:
            if st.button(prompt, key=f"{key_prefix}_{idx}", use_container_width=True):
                clicked = prompt
    return clicked


def tracing_badge() -> tuple[str, str]:
    enabled = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    project = os.getenv("LANGCHAIN_PROJECT", "default")
    if enabled:
        return (f"LangSmith: {project}", "ok")
    return ("LangSmith: off", "warn")


def clean_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content) if content is not None else ""


def extract_chat_messages(messages: Iterable[BaseMessage]) -> list[dict[str, str]]:
    """Keep only user messages and non-empty assistant messages (skip tool noise)."""
    rendered: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            text = clean_content(msg.content).strip()
            if text:
                rendered.append({"role": "user", "content": text})
        elif isinstance(msg, AIMessage):
            text = clean_content(msg.content).strip()
            if text:
                rendered.append({"role": "assistant", "content": text})
    return rendered


def thread_display_label(
    thread_id: str,
    load_messages_fn: Callable[[str], list[BaseMessage]],
    active_thread_id: str | None = None,
) -> str:
    """Return a concise readable title for a thread from its first user message."""
    prefix = "▸ " if str(thread_id) == str(active_thread_id) else "💬 "
    try:
        msgs = load_messages_fn(str(thread_id))
        for msg in msgs:
            if isinstance(msg, HumanMessage):
                text = " ".join(clean_content(msg.content).split())
                if text:
                    short = text[:28] + ("…" if len(text) > 28 else "")
                    return f"{prefix}{short}"
    except Exception:
        pass
    return f"{prefix}New chat ({str(thread_id)[:8]})"
