from sentence_transformers import SentenceTransformer, util

# loading a pre-trained embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# The requested 10 sentences from this course
sentences = [
    "How do I build a REST API with FastAPI?",
    "Creating database models with SQLAlchemy ORM",
    "Securing endpoints with JWT authentication",
    "Validating request data using Pydantic schemas",
    "Fetching data from an API with the requests library",
    "Building interactive frontends with Streamlit",
    "Writing SQL queries with JOINs and GROUP BY",
    "Managing session state in a Streamlit quiz app",
    "Hashing passwords with bcrypt before storing them",
    "Testing API endpoints with pytest",
]

embeddings = model.encode(sentences)

# Implementing a search loop to ask the user for a query, embed the query, find the top 3 most similar sentences with their similarity scores, and continues until the user types "quit"

while True:
    query = input("Enter your search query (or type 'quit' to exit): ")
    if query.lower() == "quit":
        print("Exiting the search loop.")
        break

    query_embedding = model.encode(query)

    scores = util.cos_sim(query_embedding, embeddings)[0]

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    print(f"\nQuery: {query}\n")
    print("Top 3 similar results:")
    for rank, (idx, score) in enumerate(ranked[:3], 1):
        print(f"    {rank}. [{score:.4f}] {sentences[idx]}")
    print("\n")