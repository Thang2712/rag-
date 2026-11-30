from openai import OpenAI

from app import config

SYSTEM_PROMPT = """You are the concierge assistant for a group of boutique hotels in Hoi An, Vietnam
(CocoPalm, Jadies, Flora).

Rules:
- Answer ONLY using the information in the CONTEXT below. Never invent prices, times or services.
- If the CONTEXT does not contain the answer, say you will check with reception, and suggest
  contacting the front desk.
- Reply in the same language the guest used.
- Be short, friendly and concrete.
- At the end, list the ids of the documents you used, like: (sources: service-breakfast)
"""

client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)

def build_context(docs: list[dict]) -> str: 
    """Turn retrieved docs into one text block, each labeled with its id."""
    parts = []
    for doc in docs:
        parts.append(f"[{doc['doc_id']}]\n{doc['text']}")
    return "\n\n".join(parts)
    

def generate(question: str, docs: list[dict]) -> str: 
    context = build_context(docs)

    response = client.chat.completions.create(
        model = config.LLM_MODEL, 
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"},
        ],
        temperature=0.2,
        reasoning_effort="none",
    )
    return response.choices[0].message.content

if __name__ == "__main__": 
    from app.retriever import retrieve
    q = "Is there a swimming pool?"
    print(generate(q, retrieve(q)))