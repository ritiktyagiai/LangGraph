from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv, find_dotenv
from typing import TypedDict, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI

# for history add human/ai messages tag + operator.add or messages "builtin langgraph"
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage

# load the model
load_dotenv(find_dotenv())
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

# state building
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


# node fnx

def chat_fnx(state: ChatState):
    query = state["messages"]
    res = model.invoke(query)
    return {"messages": [res]}


# building graph
graph = StateGraph(ChatState)
# create node
graph.add_node("chat_node", chat_fnx) 
# create edges
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)


workflow = graph.compile()

# invoke workflow

initialstate = {'messages': [HumanMessage(content='What is GPT fullform ?')]}
result = workflow.invoke(initialstate)

print(result["messages"][-1].text)
