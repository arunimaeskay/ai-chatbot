# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Setup UI with Streamlit (model provider, model, system prompt, web search, query)
import streamlit as st

# Page config for Streamlit App
st.set_page_config(page_title="LangGraph Agent UI", layout="centered")

# Custom UI Styling
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    
    .stButton button {
        background-color: #dc0000;
        color: white;
    }
    
    .stButton button:hover {
        background-color: #ff1e00;
    }
    
    .stTextArea textarea:focus, .stSelectbox select:focus {
        border-color: #dc0000 !important;
    }
</style>
""", unsafe_allow_html=True)

# Title and subtitle
st.title("AI Chatbot")
st.write("Create and Interact with the AI Chatbot Agents!")

# System prompt input
system_prompt = st.text_area(
    "Define your AI Agent:", 
    height=70, 
    placeholder="Type your system prompt here..."
)

# Available model names for each provider
MODEL_NAMES_GROQ = ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"]
MODEL_NAMES_OPENAI = ["gpt-4o-mini"]
MODEL_NAMES_OPENROUTER = ["openai/gpt-oss-120b"]  # OpenRouter free model

# Provider selection (Groq / OpenAI / OpenRouter)
provider = st.radio("Select Provider:", ("Groq", "OpenAI", "OpenRouter"))

# Model selection based on provider
if provider == "Groq":
    selected_model = st.selectbox("Select Groq Model:", MODEL_NAMES_GROQ)
elif provider == "OpenAI":
    selected_model = st.selectbox("Select OpenAI Model:", MODEL_NAMES_OPENAI)
elif provider == "OpenRouter":
    selected_model = st.selectbox("Select OpenRouter Model:", MODEL_NAMES_OPENROUTER)

# Optional web search toggle
allow_web_search = st.checkbox("Allow Web Search")

# User query box
user_query = st.text_area(
    "Enter your query:",
    height=150,
    placeholder="Ask Anything!"
)

# FastAPI backend endpoint
API_URL = "http://127.0.0.1:9999/chat"

# Submit button triggers chatbot call
if st.button("Ask Agent!"):
    if user_query.strip():
        import requests

        # Payload sent to FastAPI backend
        payload = {
            "model_name": selected_model,
            "model_provider": provider,
            "system_prompt": system_prompt,
            "messages": [user_query],
            "allow_search": allow_web_search
        }

        # Send request to backend
        response = requests.post(API_URL, json=payload)

        # Display the backend's response
        if response.status_code == 200:
            response_data = response.json()

            if "error" in response_data:
                st.error(response_data["error"])
            else:
                st.subheader("Agent response")
                if isinstance(response_data, dict) and "reply" in response_data:
                    st.markdown(f"**Final Response:** {response_data['reply']}")
                else:
                    st.markdown(f"**Final Response:** {response_data}")
