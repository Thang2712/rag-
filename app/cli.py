import time 

from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings

from app import config 
from app.generator import generate
from app.retriever import retrieve

HANDOFF_MESSAGE = (
    "Mình chưa có thông tin này, để mình kiểm tra với lễ tân nhé! "
    "/ Let me check with reception for you."
)

def answer(question: str) -> tuple[str, float]: 
    """Return (reply, top_score) for one question"""
    docs = retrieve(question)
    top_score = docs[0]["score"] if docs else 0.0 

    if top_score < config.SCORE_THRESHOLD:
        return HANDOFF_MESSAGE, top_score
    return generate(question, docs), top_score



def main() -> None: 
    bindings = KeyBindings()

    @bindings.add("escape", eager=True)
    def _exit(event): 
        event.app.exit(result=None)

    session = PromptSession(key_bindings=bindings)
    print("Jimmy Assisstance - nhấn ESC để thoát\n")

    while True: 
        try: 
            question = session.prompt("Khách: ")
        except (KeyboardInterrupt, EOFError): 
            break

        if question is None: 
            break 
        question = question.strip()
        if not question: 
            continue

        start = time.perf_counter()
        reply, top_score = answer(question)
        elapsed = time.perf_counter() - start 
        print(f"Bot: {reply}")
        print(f"     [top score {top_score:.3f} | {elapsed:.1f}s]\n")

if __name__ == "__main__": 
    main()