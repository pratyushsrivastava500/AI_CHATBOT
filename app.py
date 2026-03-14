# ============================================================
#  AI Chatbot  –  Groq API + Streamlit
#  Multi-turn conversation with session_state memory
# ============================================================

import os
import requests
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

# ── 1. Load environment variables ──────────────────────────
load_dotenv()  # reads .env if present


# ──2. Fetch the Available Models from Groq API ──────────────────────────

def get_groq_models(api_key):
    url = "https://api.groq.com/openai/v1/models"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    response = requests.get(url, headers=headers)
    available_models = []
    for i in response.json().get("data", []):
        available_models.append(i['id'])
    return available_models

# ── 3. Page configuration ───────────────────────────────────
st.set_page_config(
    page_title="AI Chatbot using Groq API and Streamlit",
    page_icon="🤖",
    layout="centered",
)

# ── 4. App title & description ──────────────────────────────
st.title("🤖 AI Chatbot using Groq API and Streamlit")
st.caption("Powered by Groq LLMs.Built with Streamlit.")

# ── 5. Sidebar – configuration ──────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    # API key: prefer .env → fallback to user input
    api_key_default = os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API Key",
        value=api_key_default,
        type="password",
        placeholder="gsk_...",
        help="Get your free key at https://console.groq.com",
    )

    # Model selection — fetched live from Groq API
    available_models = get_groq_models(api_key)
    model = st.selectbox(
        "Model",
        options=available_models,
        help=f"{len(available_models)} models available from Groq API.",
    )

    # System prompt
    system_prompt = st.text_area(
        "System Prompt",
        value="You are a helpful, concise, and friendly AI assistant.",
        height=100,
        help="Sets the assistant's personality / role.",
    )

    # Temperature
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.05,
                            help="Higher = more creative; lower = more focused.")

    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown(
        "**How it works**\n"
        "- Every message is stored in `st.session_state`\n"
        "- The full history is sent to Groq on each turn\n"
        "- The model sees context → handles follow-up questions"
    )

# ── 6. Session state – conversation history ─────────────────
# Each entry: {"role": "user"|"assistant", "content": "..."}
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── 7. Render existing conversation ─────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── 8. Chat input ────────────────────────────────────────────
user_input = st.chat_input("Ask me Anything...")

if user_input:
    # ── 8a. Validate API key ─────────────────────────────────
    if not api_key:
        st.error("⚠️ Please enter your Groq API key in the sidebar.")
        st.stop()

    # ── 8b. Show user message immediately ────────────────────
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # ── 8c. Build messages payload (system + full history) ───
    messages_payload = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    # ── 8d. Call Groq API ────────────────────────────────────
    try:
        client = Groq(api_key=api_key)

        with st.chat_message("assistant"):
            response = client.chat.completions.create(
                model=model,
                messages=messages_payload,
                temperature=temperature,
            )
            full_response = response.choices[0].message.content
            st.markdown(full_response)

        # ── 8e. Store assistant reply in memory ───────────────
        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )

    except Exception as e:
        st.error(f"❌ Groq API error: {e}")

# ── 9. Footer ────────────────────────────────────────────────
st.divider()
num_turns = len(st.session_state.messages) // 2
st.caption(f"Conversation turns: {num_turns}  •  Model: `{model}`")
