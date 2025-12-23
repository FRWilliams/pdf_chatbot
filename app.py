import os
import tempfile
from typing import List, Optional
import chainlit as cl
from chainlit.types import AskFileResponse
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
)

# Initialize embeddings and LLM
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0,
    streaming=True,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

@cl.on_chat_start
async def on_chat_start():
    """
    Initialize the chatbot when a new chat starts
    """
    # Welcome message
    await cl.Message(
        content="Hello! I'm a PDF chatbot. Please upload one or more PDF files to get started.",
        author="Assistant"
    ).send()
    
    # Initialize session variables
    cl.user_session.set("vector_store", None)
    cl.user_session.set("conversation_chain", None)
    cl.user_session.set("processed_files", [])

@cl.set_starters
async def set_starters():
    """
    Set quick start prompts
    """
    return [
        cl.Starter(
            label="Summarize the document",
            message="Can you summarize the main points of this document?",
            icon="/public/summary.svg"
        ),
        cl.Starter(
            label="Find specific information",
            message="What are the key findings in this document?",
            icon="/public/search.svg"
        ),
        cl.Starter(
            label="Ask about a section",
            message="Can you explain the methodology section?",
            icon="/public/help.svg"
        ),
    ]

@cl.on_message
async def on_message(message: cl.Message):
    """
    Handle incoming messages
    """
    # Get conversation chain from session
    conversation_chain = cl.user_session.get("conversation_chain")
    
    # If no PDFs processed yet, ask for upload
    if conversation_chain is None:
        await process_file_upload()
        return
    
    # Process the user's message
    await process_user_message(message, conversation_chain)

async def process_file_upload():
    """
    Handle file upload
    """
    # Ask for PDF files
    files = await cl.AskFileMessage(
        content="Please upload one or more PDF files to begin!",
        accept=["application/pdf"],
        max_size_mb=50,
        max_files=10,
        timeout=180,
    ).send()
    
    if files:
        await process_uploaded_files(files)

async def process_uploaded_files(files: List[AskFileResponse]):
    """
    Process uploaded PDF files
    """
    # Show processing message
    msg = cl.Message(content=f"Processing {len(files)} file(s)...")
    await msg.send()
    
    all_docs = []
    processed_files = []
    
    # Process each file
    for file in files:
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.content)
            tmp_file_path = tmp_file.name
        
        try:
            # Load PDF
            loader = PyPDFLoader(tmp_file_path)
            documents = loader.load()
            
            # Split into chunks
            docs = text_splitter.split_documents(documents)
            all_docs.extend(docs)
            processed_files.append(file.name)
            
            # Clean up temp file
            os.unlink(tmp_file_path)
            
        except Exception as e:
            await cl.Message(
                content=f"Error processing {file.name}: {str(e)}"
            ).send()
            continue
    
    if not all_docs:
        await cl.Message(
            content="No valid PDF content could be extracted. Please try different files."
        ).send()
        return
    
    # Create vector store
    vector_store = Chroma.from_documents(
        documents=all_docs,
        embedding=embeddings,
        persist_directory="./vector_store"
    )
    
    # Create conversation chain
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        ),
        memory=memory,
        return_source_documents=True,
        verbose=True
    )
    
    # Store in session
    cl.user_session.set("vector_store", vector_store)
    cl.user_session.set("conversation_chain", conversation_chain)
    cl.user_session.set("processed_files", processed_files)
    
    # Send success message
    file_list = "\n".join([f"• {f}" for f in processed_files])
    await cl.Message(
        content=f"✅ Successfully processed {len(processed_files)} file(s):\n{file_list}\n\nYou can now ask questions about the documents!",
        author="Assistant"
    ).send()

async def process_user_message(message: cl.Message, conversation_chain):
    """
    Process user questions with the conversation chain
    """
    # Create callback handler for streaming
    cb = cl.AsyncLangchainCallbackHandler(
        stream_final_answer=True,
        answer_prefix_tokens=["FINAL", "ANSWER"]
    )
    
    # Send empty message for streaming response
    msg = cl.Message(content="")
    await msg.send()
    
    # Get response
    response = await cl.make_async(conversation_chain)(
        {"question": message.content},
        callbacks=[cb]
    )
    
    # Get answer and source documents
    answer = response["answer"]
    source_documents = response.get("source_documents", [])
    
    # Update message with answer
    msg.content = answer
    await msg.update()
    
    # Add source citations if available
    if source_documents:
        sources_text = "\n\n**Sources:**\n"
        seen_sources = set()
        
        for i, doc in enumerate(source_documents):
            source_name = doc.metadata.get("source", f"Document {i+1}")
            page = doc.metadata.get("page", "N/A")
            source_key = f"{source_name}_page{page}"
            
            if source_key not in seen_sources:
                sources_text += f"• {source_name} (page {page})\n"
                seen_sources.add(source_key)
        
        await cl.Message(content=sources_text).send()

@cl.on_chat_end
def on_chat_end():
    """
    Cleanup when chat ends
    """
    print("Chat ended")

# Chainlit configuration
@cl.password_auth_callback
def auth_callback(username: str, password: str):
    """
    Optional authentication callback
    """
    # Add your authentication logic here
    # For simplicity, you can skip authentication by removing this
    if (username, password) == ("admin", "admin"):
        return cl.User(identifier="admin", metadata={"role": "admin"})
    else:
        return None

if __name__ == "__main__":
    # Run the Chainlit app
    chainlit_config = {
        "name": "PDF Chatbot",
        "theme": "light",  # or "dark"
        "logo": "https://chainlit.io/logo.png",  # Add your logo URL
        "description": "Chat with your PDF documents using AI",
    }
    
    # Start the app
    cl.run(app_path="app.py", **chainlit_config)
    