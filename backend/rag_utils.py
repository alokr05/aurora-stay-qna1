
from langchain_openai import ChatOpenAI
import os

# Combine semantic similarity with keyword relevance for the top-k chunks
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    import math
    import re
    from collections import Counter

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    total = vectorstore.index.ntotal
    if total == 0:
        return []
    candidates = vectorstore.similarity_search_with_score(query, k=total)
    stopwords = set((
        "a an and are as at be been but by can could do does for from has have how i in "
        "is it its my of on or our so than that the their there they this to was what "
        "when where which who will with you your"
    ).split())

    def terms(text):
        result = []
        for term in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
            if term not in stopwords:
                result.append(term)
                if "-" in term:
                    result.extend(part for part in term.split("-") if part not in stopwords)
        return result

    counts = [Counter(terms(doc.page_content)) for doc, _ in candidates]
    lengths = [sum(count.values()) for count in counts]
    average_length = sum(lengths) / len(lengths)
    document_frequency = Counter(term for count in counts for term in count)
    lexical_scores = [0.0] * len(candidates)
    for term in set(terms(query)):
        frequency = document_frequency[term]
        if not frequency:
            continue
        idf = math.log1p((len(candidates) - frequency + 0.5) / (frequency + 0.5))
        for i, count in enumerate(counts):
            occurrences = count[term]
            if occurrences:
                length_norm = 0.25 + 0.75 * lengths[i] / average_length
                lexical_scores[i] += idf * occurrences * 2.2 / (occurrences + 1.2 * length_norm)

    max_lexical = max(lexical_scores)
    # FAISS stores normalized embeddings and returns squared L2 distances.
    def combined_score(i):
        semantic = 1 - float(candidates[i][1]) / 2
        lexical = lexical_scores[i] / max_lexical if max_lexical else 0
        return semantic + 0.1 * lexical

    ranked = sorted(range(len(candidates)), key=combined_score, reverse=True)
    selected = []
    duplicates = Counter()
    for i in ranked:
        content = candidates[i][0].page_content
        body = (line for line in content.splitlines() if not line.startswith("#"))
        key = " ".join(" ".join(body).split())
        if duplicates[key] < 2:
            selected.append(i)
            duplicates[key] += 1
            if len(selected) == k:
                break
    if len(selected) < k:
        selected_set = set(selected)
        for i in ranked:
            if i not in selected_set:
                selected.append(i)
                if len(selected) == k:
                    break
    return [
        f"Content:\n{candidates[i][0].page_content}\n\nMetadata:\n{candidates[i][0].metadata}"
        for i in selected
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, exclusions, limitations, exceptions, or coverage details.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent property details, prices, deadlines, fees, or exceptions. Do not apply another property's details to the requested property.
    10. If the information is incomplete, answer the parts supported by the context and clearly say what is unknown. If the retrieved information conflicts, mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
