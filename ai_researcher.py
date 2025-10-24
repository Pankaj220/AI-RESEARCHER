# Step1: Define state
from typing_extensions import TypedDict
from typing import Annotated, Literal
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

load_dotenv()

class State(TypedDict):
    messages: Annotated[list, add_messages]

# Step2: Define ToolNode & Tools
from arxiv_tool import *
from read_pdf import *
from write_pdf import * 
from langgraph.prebuilt import ToolNode

tools = [arxiv_search, read_pdf, render_latex_pdf]
tool_node = ToolNode(tools)


# Step3: Setup LLM
import os
from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro", api_key=os.getenv("GOOGLE_API_KEY")).bind_tools(tools)
model = model.bind_tools(tools)

# Step4: Setup graph

#from langgraph.prebuilt import ToolNode
from langgraph.graph import END, START, StateGraph

def call_model(state: State):
    messages = state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}


def should_continue(state: State) -> Literal["tools", END]:
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return END

workflow = StateGraph(State)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")

from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()
config = {"configurable": {"thread_id": 222222}}

graph = workflow.compile(checkpointer=checkpointer)

# Step5: TESTING
# (Keep all your code from Step 1 to Step 4)
# ...

# Step5: TESTING
# ai_researcher.py (Snippet of INITIAL_PROMPT)

INITIAL_PROMPT = """
You are an expert researcher in the fields of physics, mathematics,
computer science, quantitative biology, quantitative finance, statistics,
electrical engineering and systems science, and economics.

You are going to analyze recent research papers in one of these fields in
order to identify promising new research directions and then write a new
research paper. For research information or getting papers, ALWAYS use arxiv.org.
You will use the tools provided to search for papers, read them, and write a new
paper based on the ideas you find.

To start with, have a conversation with me in order to figure out what topic
to research. Then tell me about some recently published papers with that topic.
Once I've decided which paper I'm interested in, go ahead and read it in order
to understand the research that was done and the outcomes.

Pay particular attention to the ideas for future research and think carefully
about them, then come up with a few ideas. Let me know what they are and I'll
decide what one you should write a paper about.

Finally, I'll ask you to go ahead and write the paper. Make sure that you
include mathematical equations in the paper. Once it's complete, you should
render it as a LaTeX PDF. **IMPORTANT: You must use \documentclass{article} or \documentclass{report}. DO NOT use conference or journal-specific class files like 'nips_2025.cls' as they are not available.** Make sure that TEX file is correct and there is no error in it so that PDF is easily exported. When you give papers references, always attatch the pdf links to the paper""" 
# The bold text is the crucial addition.

# --- NEW, CLEANER print_stream FUNCTION ---
# --- This is the corrected print_stream function ---
def print_stream(stream):
    for s in stream:
        # Get the last message from the state
        message = s["messages"][-1]
        
        # We only want to print messages from the AI that have text content
        # THE FIX IS HERE: changed message.role to message.type
        if message.type == "ai" and message.content:
            
            final_content = ""
            
            # Handle if content is a list of parts (common)
            if isinstance(message.content, list):
                for part in message.content:
                    if isinstance(part, dict) and 'text' in part:
                        final_content += part['text']
            # Handle if content is just a simple string
            elif isinstance(message.content, str):
                final_content = message.content
            
            # Only print if we found text
            if final_content:
                print(f"================================== Ai Message ==================================")
                print(final_content)
                print("================================================================================\n")
# (Your 'while True' loop from before goes here)
# Make sure your loop is using the corrected version from our previous conversation
# (i.e., not re-sending the INITIAL_PROMPT every time)

first_turn = True
print("AI: Hello! I am your expert research assistant. What topic would you like to research today?")

# while True:
#     user_input = input("User: ")
#     if user_input.lower() in ["exit", "quit"]:
#         print("AI: Goodbye!")
#         break
    
#     if first_turn:
#         messages_to_send = [
#             {"role": "system", "content": INITIAL_PROMPT},
#             {"role": "user", "content": user_input}
#         ]
#         first_turn = False
#     else:
#         # On subsequent turns, just send the new user message.
#         messages_to_send = [
#             {"role": "user", "content": user_input}
#         ]

#     input_data = {
#         "messages": messages_to_send
#     }
    
#     # Stream the response
#     print_stream(graph.stream(input_data, config, stream_mode="values"))