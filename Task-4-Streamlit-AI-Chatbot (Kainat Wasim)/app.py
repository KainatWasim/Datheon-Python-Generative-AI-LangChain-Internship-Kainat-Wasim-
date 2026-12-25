"""Streamlit web interface for the AI Agent Chatbot."""

from collections.abc import Iterator

import streamlit as st

from agent import Agent, build_model
from config import ConfigError, Settings, load_settings
from main import MAX_QUERY_LENGTH, PREVIEW_LENGTH, friendly_error

APP_TITLE = "AI Agent Chatbot"
APP_SUBTITLE = "Your Intelligent Multi-Tool AI Assistant"
FOOTER_TEXT = "Designed by Kainat Wasim"

TOOLS_INFO = [
    ("web_search", "Search the internet with DuckDuckGo and cite source URLs."),
    ("calculator", "Evaluate arithmetic expressions accurately and safely."),
    ("file_reader", "Read local .txt files from the project data/ folder."),
]

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {
  --bg: #0A0A0A;
  --sidebar: #111111;
  --card: #171717;
  --text: #F5F5F5;
  --muted: #A3A3A3;
  --border: #262626;
  --gold: #D4AF37;
  --gold-soft: rgba(212, 175, 55, 0.10);
  --gold-border: rgba(212, 175, 55, 0.38);
}

html, body, .stApp {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: "DM Sans", -apple-system, BlinkMacSystemFont, sans-serif;
}

.main .block-container {
  max-width: 860px;
  padding-top: 1.75rem;
  padding-bottom: 6.5rem;
}

/* Header card */
.hero-header {
  background-color: var(--card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.4rem 1.6rem;
  margin-bottom: 1.75rem;
}

.hero-title {
  margin: 0;
  font-family: "Plus Jakarta Sans", sans-serif;
  font-size: clamp(1.5rem, 2.6vw, 2rem);
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
  line-height: 1.2;
}

.hero-subtitle {
  margin: 0.4rem 0 0;
  font-size: 0.95rem;
  color: var(--muted);
}

.hero-divider {
  width: 48px;
  height: 2px;
  background-color: var(--gold);
  border-radius: 2px;
  margin-top: 0.9rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background-color: var(--sidebar) !important;
  border-right: 1px solid var(--border);
}

.sidebar-brand {
  font-family: "Plus Jakarta Sans", sans-serif;
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--text);
  margin: 0;
}

.sidebar-sub {
  font-size: 0.82rem;
  color: var(--muted);
  margin: 0.25rem 0 0.75rem;
  line-height: 1.4;
}

.sidebar-meta {
  font-family: "JetBrains Mono", monospace;
  font-size: 0.75rem;
  color: var(--muted);
  padding: 0.45rem 0.65rem;
  background-color: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  word-break: break-all;
}

.tool-card {
  background-color: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.75rem 0.85rem;
  margin-bottom: 0.6rem;
}

.tool-name {
  font-family: "JetBrains Mono", monospace;
  font-size: 0.82rem;
  font-weight: 500;
  color: var(--gold);
  margin: 0;
}

.tool-desc {
  font-size: 0.8rem;
  color: var(--muted);
  margin: 0.25rem 0 0;
  line-height: 1.45;
}

/* Clear Chat button */
section[data-testid="stSidebar"] div.stButton > button {
  background-color: var(--card);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.55rem 1rem;
  font-weight: 500;
  transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
}

section[data-testid="stSidebar"] div.stButton > button:hover {
  border-color: var(--gold);
  color: var(--gold);
  background-color: var(--gold-soft);
}

/* Chat bubbles */
div[data-testid="stChatMessage"] {
  background-color: var(--card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1rem 1.2rem;
  margin-bottom: 0.9rem;
  gap: 0.85rem;
}

div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background-color: var(--gold-soft);
  border-color: var(--gold-border);
}

div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li {
  color: var(--text);
  font-size: 0.95rem;
  line-height: 1.65;
}

div[data-testid="stChatMessage"] a {
  color: var(--gold);
  text-decoration: underline;
  text-underline-offset: 2px;
}

/* Status box & code blocks */
div[data-testid="stExpander"],
div[data-testid="stStatusWidget"] {
  background-color: #111111;
  border: 1px solid var(--border);
  border-radius: 12px;
}

code, pre {
  font-family: "JetBrains Mono", monospace !important;
  font-size: 0.83rem !important;
}

pre {
  background-color: #0D0D0D !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}

/* Bottom chat input dock */
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div {
  background-color: var(--bg) !important;
}

div[data-testid="stChatInput"] {
  background-color: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  transition: border-color 0.15s ease;
}

div[data-testid="stChatInput"]:focus-within {
  border-color: var(--gold) !important;
  box-shadow: 0 0 0 1px rgba(212, 175, 55, 0.25) !important;
}

div[data-testid="stChatInput"] textarea {
  color: var(--text) !important;
  font-family: "DM Sans", sans-serif !important;
  font-size: 0.95rem !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
  color: #737373 !important;
}

div[data-testid="stChatInput"] button {
  color: var(--gold) !important;
}

/* Empty state card */
.welcome-card {
  background-color: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.25rem 1.4rem;
  color: var(--muted);
  font-size: 0.92rem;
  line-height: 1.6;
  margin-bottom: 1.25rem;
}

/* Footer */
.app-footer {
  margin-top: 2rem;
  padding: 0.9rem 0 0.25rem;
  border-top: 1px solid var(--border);
  text-align: center;
  font-size: 0.82rem;
  color: var(--muted);
}

.app-footer span {
  color: var(--gold);
  font-weight: 500;
}

.sidebar-footer {
  margin-top: 1.25rem;
  padding-top: 0.85rem;
  border-top: 1px solid var(--border);
  text-align: center;
  font-size: 0.78rem;
  color: var(--muted);
}

.sidebar-footer span {
  color: var(--gold);
  font-weight: 500;
}

@media (max-width: 640px) {
  .main .block-container {
    padding-left: 0.85rem;
    padding-right: 0.85rem;
    padding-top: 1rem;
  }

  .hero-header {
    padding: 1.1rem 1.15rem;
  }

  div[data-testid="stChatMessage"] {
    padding: 0.85rem 0.95rem;
  }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_agent_and_settings() -> tuple[Agent, Settings]:
    """Load settings and cache the LangChain Agent across reruns."""
    settings = load_settings()
    agent = Agent(build_model(settings), settings.max_steps)
    return agent, settings


def render_sidebar(model_name: str | None) -> None:
    """Render sidebar with tools list, model name, Clear Chat button, and footer."""
    with st.sidebar:
        st.markdown(f'<p class="sidebar-brand">{APP_TITLE}</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="sidebar-sub">{APP_SUBTITLE}</p>', unsafe_allow_html=True)
        if model_name:
            st.markdown(f'<div class="sidebar-meta">Model: {model_name}</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown("##### Available Tools")
        for name, description in TOOLS_INFO:
            st.markdown(
                f"""
                <div class="tool-card">
                  <p class="tool-name">{name}</p>
                  <p class="tool-desc">{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown(
            f'<div class="sidebar-footer"><span>{FOOTER_TEXT}</span></div>',
            unsafe_allow_html=True,
        )


def render_header() -> None:
    """Render the main header card."""
    st.markdown(
        f"""
        <div class="hero-header">
          <h1 class="hero-title">{APP_TITLE}</h1>
          <p class="hero-subtitle">{APP_SUBTITLE}</p>
          <div class="hero-divider"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render the mandatory visible footer."""
    st.markdown(
        f'<div class="app-footer"><span>{FOOTER_TEXT}</span></div>',
        unsafe_allow_html=True,
    )


def render_trace(trace: list[dict[str, object]]) -> None:
    """Display saved tool actions and results in a collapsed status box."""
    if not trace:
        return
    label = f"Tool activity ({len(trace)} step{'s' if len(trace) != 1 else ''})"
    with st.status(label, state="complete", expanded=False):
        for item in trace:
            if item["kind"] == "action":
                st.markdown(f"**Calling** `{item['tool']}`")
                if item["text"]:
                    st.code(str(item["text"]), language="text")
            elif item["kind"] == "observation":
                status_text = "Success" if item["ok"] else "Failed"
                st.markdown(f"**Result** `{item['tool']}` - {status_text}")
                obs_text = str(item["text"])
                preview = obs_text[:PREVIEW_LENGTH]
                if len(obs_text) > PREVIEW_LENGTH:
                    preview += " ..."
                st.code(preview, language="text")


def main() -> None:
    """Run the Streamlit chatbot application."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    try:
        agent, settings = get_agent_and_settings()
    except ConfigError as exc:
        render_sidebar(None)
        render_header()
        st.error(f"Configuration error: {exc}")
        render_footer()
        return
    except Exception as exc:
        render_sidebar(None)
        render_header()
        st.error(f"Startup error: {friendly_error(exc)}")
        render_footer()
        return

    render_sidebar(settings.model)
    render_header()

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="welcome-card">
              Ask a question below to get started. The agent can search the web, run safe
              calculations, and read local <code>.txt</code> files from your project
              <code>data/</code> folder while keeping context across the conversation.
            </div>
            """,
            unsafe_allow_html=True,
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and message.get("trace"):
                render_trace(message["trace"])
            st.markdown(message["content"])

    prompt = st.chat_input(
        "Type your message (max 2,000 characters)...",
        max_chars=MAX_QUERY_LENGTH,
    )

    if prompt:
        query = prompt.strip()
        if not query:
            st.warning("Please type a question.")
        elif len(query) > MAX_QUERY_LENGTH:
            st.warning(f"Keep questions under {MAX_QUERY_LENGTH} characters.")
        else:
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                status_box = st.status("Thinking...", expanded=True)
                answer_placeholder = st.empty()
                trace: list[dict[str, object]] = []
                collected_chunks: list[str] = []
                stream_error: str | None = None
                had_tool_failure = False
                answer_ok = True

                def token_generator() -> Iterator[str]:
                    nonlocal stream_error, had_tool_failure, answer_ok
                    try:
                        for event in agent.run(
                            query,
                            history=history,
                            stream_tokens=True,
                        ):
                            if event.kind == "action":
                                status_box.update(
                                    label=f"Running {event.tool}...",
                                    state="running",
                                )
                                with status_box:
                                    st.markdown(f"**Calling** `{event.tool}`")
                                    if event.text:
                                        st.code(event.text, language="text")
                                trace.append({
                                    "kind": "action",
                                    "tool": event.tool,
                                    "text": event.text,
                                    "ok": True,
                                })
                            elif event.kind == "observation":
                                if not event.ok:
                                    had_tool_failure = True
                                status_text = "Success" if event.ok else "Failed"
                                preview = event.text[:PREVIEW_LENGTH]
                                if len(event.text) > PREVIEW_LENGTH:
                                    preview += " ..."
                                with status_box:
                                    st.markdown(
                                        f"**Result** `{event.tool}` - {status_text}"
                                    )
                                    st.code(preview, language="text")
                                trace.append({
                                    "kind": "observation",
                                    "tool": event.tool,
                                    "text": event.text,
                                    "ok": event.ok,
                                })
                            elif event.kind == "token":
                                status_box.update(
                                    label="Writing response...",
                                    state="running",
                                )
                                collected_chunks.append(event.text)
                                yield event.text
                            elif event.kind == "answer":
                                answer_ok = event.ok
                                if not event.ok:
                                    stream_error = event.text
                                elif event.text:
                                    collected_chunks.append(event.text)
                                    yield event.text
                    except ConfigError as exc:
                        stream_error = str(exc)
                    except GeneratorExit:
                        stream_error = "Streaming was interrupted. Please try again."
                        raise
                    except Exception as exc:
                        stream_error = friendly_error(exc)

                streamed_output = answer_placeholder.write_stream(token_generator())
                final_text = "".join(collected_chunks).strip() or (
                    streamed_output.strip() if isinstance(streamed_output, str) else ""
                )

                if stream_error or not answer_ok:
                    status_box.update(
                        label="Stopped with error",
                        state="error",
                        expanded=True,
                    )
                    answer_placeholder.empty()
                    st.error(
                        stream_error
                        or "Unable to generate a response. Please try again."
                    )
                elif not final_text:
                    status_box.update(
                        label="No response received",
                        state="error",
                        expanded=False,
                    )
                    st.error(
                        "The response stream ended unexpectedly. Please try again."
                    )
                else:
                    summary = (
                        f"Completed ({len(trace)} tool step{'s' if len(trace) != 1 else ''})"
                        if trace
                        else "Completed"
                    )
                    if had_tool_failure:
                        summary += " - tool reported an error"
                    status_box.update(
                        label=summary,
                        state="complete",
                        expanded=False,
                    )

                    st.session_state.messages.append(
                        {"role": "user", "content": query}
                    )
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": final_text,
                        "trace": trace,
                    })

    render_footer()


if __name__ == "__main__":
    main()