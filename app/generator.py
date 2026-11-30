from openai import OpenAI

from app import config

SYSTEM_PROMPT = """..."""

client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)

def build_context(docs: list[dict]) -> str: 
    """Turn retrieved docs into one text block, each labeled with its id."""
    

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
    q = "mấy giờ ăn sáng ?"
    print(generate(q, retrieve(q)))