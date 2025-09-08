import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- 1. Load Environment Variables ---
# Use the new environment variable for Google
os.environ["GOOGLE_API_KEY"] = "Add your key here"

# --- 2. Load the Document ---
loader = PyPDFLoader("document.pdf")
docs = loader.load()

# --- 3. Split the Document into Chunks ---
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
splits = text_splitter.split_documents(docs)

# --- 4. Create the Vector Store (The "Retriever") ---
# Use Google's embedding model instead of OpenAI's
vectorstore = Chroma.from_documents(documents=splits, embedding=GoogleGenerativeAIEmbeddings(model="models/embedding-001"))
retriever = vectorstore.as_retriever()

# --- 5. Create the RAG Chain ---
# Define the Gemini model you will use.
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# The prompt template remains the same.
prompt = ChatPromptTemplate.from_template("""Answer the following question based only on the provided context:

<context>
{context}
</context>

Question: {input}""")

# The chains are constructed in the exact same way.
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# --- 6. Ask a Question ---
question = "tell me about numpy"
response = retrieval_chain.invoke({"input": question})

print(response["answer"])