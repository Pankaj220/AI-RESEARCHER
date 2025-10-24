import streamlit as st
from ai_researcher import INITIAL_PROMPT, graph, config
from pathlib import Path
import logging
from langchain_core.messages import AIMessage

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Basic app config
st.set_page_config(page_title="Research AI Agent", page_icon="📄")
st.title("📄 Research AI Agent")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    logger.info("Initialized chat history")

if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None

# --- CHANGE 1: Display existing chat history ---
# This makes the chat persistent on the screen
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat interface
user_input = st.chat_input("What research topic would you like to explore?")

if user_input:
    # Log and display user input
    logger.info(f"User input: {user_input}")
    
    # Add user message to state and display it
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # --- CHANGE 2: Fix agent input logic ---
    # The graph's MemorySaver handles history. We just send the new message.
    # But for the *first* message, we must also send the system prompt.
    if len(st.session_state.chat_history) == 1: # This is the first user message
        chat_input = {"messages": [
            {"role": "system", "content": INITIAL_PROMPT},
            {"role": "user", "content": user_input}
        ]}
        logger.info("First turn: Sending system prompt + user input.")
    else: # The graph already has the history (including system prompt)
        chat_input = {"messages": [
            {"role": "user", "content": user_input}
        ]}
        logger.info("Subsequent turn: Sending only user input.")

    # --- CHANGE 3: Fix streaming UI ---
    with st.chat_message("assistant"):
        
        # This generator function will extract text chunks from the stream
        def get_text_chunks(stream):
            full_response_content = "" # Keep track of content
            
            for s in stream:
                message = s["messages"][-1]
                
                # Log tool calls (don't yield)
                if getattr(message, "tool_calls", None):
                    for tool_call in message.tool_calls:
                        logger.info(f"Tool call: {tool_call['name']}")
                
                # Yield AI text content
                if isinstance(message, AIMessage) and message.content:
                    # The message.content will grow with each token.
                    # We need to yield only the *new* part.
                    new_content = ""
                    if isinstance(message.content, str):
                        new_content = message.content
                    elif isinstance(message.content, list): # Handle multipart
                        for part in message.content:
                            if isinstance(part, dict) and 'text' in part:
                                new_content += part['text']
                    
                    # Yield only the new text
                    if len(new_content) > len(full_response_content):
                        new_chunk = new_content[len(full_response_content):]
                        full_response_content = new_content # Update our tracker
                        yield new_chunk

        # st.write_stream renders the stream and returns the full string
        stream_generator = get_text_chunks(graph.stream(chat_input, config, stream_mode="values"))
        full_response = st.write_stream(stream_generator)

    # Add final response to history
    if full_response:
        st.session_state.chat_history.append({"role": "assistant", "content": full_response})