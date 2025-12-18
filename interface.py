import streamlit as st
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from collections import defaultdict
from langgraph.graph import MessagesState, StateGraph
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import END
import time
from langchain_google_genai import ChatGoogleGenerativeAI
import asyncio
import sys
from google.api_core.exceptions import ResourceExhausted  # Import for error handling

# 1. Windows Event Loop Fix
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

def get_or_create_eventloop():
    try:
        return asyncio.get_event_loop()
    except RuntimeError as ex:
        if "There is no current event loop in thread" in str(ex):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop
        raise ex

# 2. Page Configuration
st.set_page_config(page_title="AthleanX Fitness", page_icon="💪", layout="wide")

load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.environ.get("LANGCHAIN_API_KEY", "")
    
# FIX 1: Using the stable model with higher free limits
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index_name = "fitness-chatbot-enhanced"

# 3. Pinecone Index Creation & Wait Logic
try:
    existing_indexes = pc.list_indexes().names()
    if index_name not in existing_indexes:
        with st.spinner("Creating Pinecone Index (Please wait)..."):
            pc.create_index(
                name=index_name,
                dimension=768,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
            # Wait until index is ready
            while not pc.describe_index(index_name).status['ready']:
                time.sleep(1)
except Exception as e:
    st.error(f"Error connecting to Pinecone: {e}")

index = pc.Index(index_name)
embed_model = SentenceTransformer('multi-qa-mpnet-base-dot-v1')

# 4. Tool Definition
@tool(response_format="content_and_artifact")
def retrieve(query: str):
    """Retrieve detailed fitness information, including exercises, nutrition, and injury prevention strategies."""
    query_embedding = embed_model.encode(query).tolist()
    results = index.query(vector=query_embedding, top_k=5, include_metadata=True)
    
    chunk_ids = set()
    video_ids = set()

    # Logic to process matches and group by video
    for match in results.matches:
        chunk_id = match['id']
        try:
            video_id, chunk_info = chunk_id.split('_', 1)
            chunk_number, total_chunks = chunk_info.split(' of ')

            if video_id not in video_ids:
                video_ids.add(video_id)
                for i in range(1, int(total_chunks) + 1):
                    chunk_ids.add(f"{video_id}_{i} of {total_chunks}")
            
            if len(video_ids) >= 3:
                break
        except ValueError:
            continue

    chunk_ids_list = list(chunk_ids)
    
    if not chunk_ids_list:
        return "No relevant context found.", {}

    results = index.fetch(ids=chunk_ids_list)
    video_chunks = defaultdict(list)

    for chunk_id, chunk_data in results.vectors.items():
        video_id = chunk_data['metadata']['video_id']
        chunk_content = chunk_data['metadata']['content']
        thumbnail_url = chunk_data['metadata'].get('thumbnail_url', None)
        title = chunk_data['metadata'].get('title', None)
        
        # FIX 2: Corrected the f-string syntax
        video_url = f"https://www.youtube.com/watch?v={video_id}"
        
        video_chunks[video_id].append((chunk_id, chunk_content, thumbnail_url, video_url, title))

    complete_transcripts = {}

    for video_id, chunks in video_chunks.items():
        chunks.sort(key=lambda x: int(x[0].split('_')[1].split(' of ')[0]))
        complete_transcript = " ".join(chunk_content for _, chunk_content, _, _, _ in chunks)
        
        if chunks:
            thumbnail_url = chunks[0][2]
            video_url = chunks[0][3]
            title = chunks[0][4]
            
            complete_transcripts[video_id] = {
                "transcript": complete_transcript,
                "thumbnail_url": thumbnail_url,
                "video_url": video_url,
                "title": title
            }
            
    final_context = []
    for video_id, data in complete_transcripts.items():
        final_context.append(f"{data['transcript']}")
    final_context_document = "\n\n".join(final_context)
        
    return final_context_document, complete_transcripts


def query_or_respond(state: MessagesState):
    llm_with_tools = llm.bind_tools([retrieve])
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

tools = ToolNode([retrieve])

def generate(state: MessagesState):
    recent_tool_messages = []
    for message in reversed(state["messages"]):
        if message.type == "tool":
            recent_tool_messages.append(message)
        else:
            break
    tool_messages = recent_tool_messages[::-1]

    all_transcripts = {}
    docs_content = ""
    for doc in tool_messages:
        docs_content += str(doc.content)
        if hasattr(doc, 'artifact') and doc.artifact:
            all_transcripts.update(doc.artifact)

    # Note for Demo: This prompt allows general knowledge if context is missing
    system_message_content = f"""
    You are a professional fitness and workout assistant specializing in providing evidence-based advice tailored to beginners.
    
    CONTEXT:
    {docs_content}
    
    INSTRUCTIONS:
    1. Prioritize the provided CONTEXT specifically.
    2. If the CONTEXT contains the answer, use it and cite the video.
    3. If the CONTEXT is missing (e.g., for general questions like 'lower back pain' if not in database), 
       use your general fitness knowledge to answer helpfully, but mention that you don't have a specific video recommendation for it yet.
    """
    
    conversation_messages = [
        message
        for message in state["messages"]
        if message.type in ("human", "system")
        or (message.type == "ai" and not message.tool_calls)
    ]
    prompt = [SystemMessage(system_message_content)] + conversation_messages
    response = llm.invoke(prompt)

    return {"messages": [response]}

# 5. Graph Definition
graph_builder = StateGraph(MessagesState)
graph_builder.add_node("query_or_respond", query_or_respond)
graph_builder.add_node("tools", tools)
graph_builder.add_node("generate", generate)

graph_builder.set_entry_point("query_or_respond")
graph_builder.add_conditional_edges(
    "query_or_respond",
    tools_condition,
    {END: END, "tools": "tools"},
)
graph_builder.add_edge("tools", "generate")
graph_builder.add_edge("generate", END)

graph = graph_builder.compile()

# 6. Sidebar & UI
with st.sidebar:
    st.header("Disclaimer")
    st.markdown("This chatbot is for informational purposes only. Always consult with a qualified healthcare professional before starting any new fitness or nutrition program.")
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

with st.container():
    col1, col2, col3 = st.columns([1, 6, 1])
    with col2:
        st.markdown("<h2 style='text-align: center;'>AthleanX Fitness</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; font-weight: bold;'>Ask me about workouts, nutrition, or injury prevention!</p>", unsafe_allow_html=True)

with st.container():
    col1, col2 = st.columns(2)
    with col1:
        if st.button("How to fix shoulder pain during bench press?"):
            st.session_state.current_question = "How to fix shoulder pain during bench press?"
        if st.button("What about lower back pain?"):
            st.session_state.current_question = "What about lower back pain?"
    with col2:
        if st.button("Exercises for posture?"):
            st.session_state.current_question = "I sit at a desk all day. What exercises can help with posture?"
        if st.button("Full body workout for beginners?"):
            st.session_state.current_question = "Can you suggest a full-body workout routine for beginners?"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_question" not in st.session_state:
    st.session_state.current_question = None

def add_message(role, content, recommendations=None, response_time=None):
    st.session_state.chat_history.append({
        "role": role,
        "content": content,
        "recommendations": recommendations,
        "response_time": response_time
    })

def display_chat_history():
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"], unsafe_allow_html=True)

            if message.get("recommendations"):
                st.subheader("Video Recommendations:")
                cols = st.columns(min(3, len(message["recommendations"])))

                for idx, (video_id, data) in enumerate(list(message["recommendations"].items())[:3]):
                    with cols[idx]:
                        if data.get('thumbnail_url'):
                            st.image(data['thumbnail_url'], use_container_width=True)
                        st.write(f"**{data['title']}**")
                        st.markdown(f"[Watch Video]({data['video_url']})")

async def stream_response(prompt):
    start_time = time.time()
    with st.chat_message("assistant"):  
        with st.spinner("✨ Gathering fitness insights... ✨"):
            message_placeholder = st.empty()
            full_response = ""
            all_transcripts = {}

            # Using graph.astream logic
            async for message, metadata in graph.astream(
                {"messages": [HumanMessage(content=prompt)]},
                stream_mode="messages",
            ):
                if not isinstance(message, HumanMessage) and message.type != "tool" and message.content:
                    full_response += message.content
                    message_placeholder.markdown(full_response + "▌", unsafe_allow_html=True)

                if message.type == "tool" and hasattr(message, 'artifact') and message.artifact:
                    all_transcripts.update(message.artifact)

            # Final AI response display
            message_placeholder.markdown(full_response.strip(), unsafe_allow_html=True)

            # Display recommendations
            if all_transcripts:
                st.subheader("Video Recommendations:")
                cols = st.columns(min(3, len(all_transcripts)))
                for idx, (video_id, data) in enumerate(list(all_transcripts.items())[:3]):
                    with cols[idx]:
                        if data.get('thumbnail_url'):
                            st.image(data['thumbnail_url'], use_container_width=True)
                        st.write(f"**{data['title']}**")
                        st.markdown(f"[Watch Video]({data['video_url']})")
    
    return full_response, all_transcripts, time.time() - start_time

loop = get_or_create_eventloop()

# Display chat history FIRST so the UI looks consistent
display_chat_history()

# FIX 3: Robust Error Handling (try/except)
if st.session_state.current_question:
    add_message("user", st.session_state.current_question)
    with st.chat_message("user"):
        st.markdown(st.session_state.current_question)
    
    try:
        response, recommendations, response_time = loop.run_until_complete(
            stream_response(st.session_state.current_question)
        )
        add_message("assistant", response, recommendations, response_time)
        st.session_state.current_question = None
        st.rerun()
    except ResourceExhausted:
        st.error("⏳ API Quota Exceeded. Please wait 1-2 minutes before trying again.")
        st.session_state.current_question = None
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        st.session_state.current_question = None

if prompt := st.chat_input("What's your fitness or nutrition question?"):
    add_message("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)
    
    try:
        response, recommendations, response_time = loop.run_until_complete(
            stream_response(prompt)
        )
        add_message("assistant", response, recommendations, response_time)
        st.rerun()
    except ResourceExhausted:
        st.error("⏳ API Quota Exceeded. Please wait 1-2 minutes before trying again.")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")