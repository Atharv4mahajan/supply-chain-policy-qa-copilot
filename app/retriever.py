def retrieve_documents(vector_store, question: str):
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    return retriever.invoke(question)
