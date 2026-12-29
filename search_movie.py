from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
import chromadb
from dotenv import load_dotenv
import os
load_dotenv()
api_key=os.getenv("GROQ_API_KEY")

llm = ChatGroq(
        groq_api_key=api_key,
        model="openai/gpt-oss-120b",
        temperature=0.1,
        max_tokens=512,
        
    )


def searcher(q):

    
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encode(q)
    

    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection("movies_data")

    query=q
    query_embedding=embeddings.tolist()
    result=collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    retrived_chunks=result["documents"][0]

    contex="\n".join(retrived_chunks)

    prompt=f"""only use given contex to generate the answer for the query 
                Contex:{contex},
                Query:{query}"""

    response=llm.invoke(prompt)
    return response.content

res=searcher("suggest me some funny movie titles")
print(res)