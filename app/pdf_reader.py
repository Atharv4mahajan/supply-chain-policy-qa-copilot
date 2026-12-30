import pymupdf

def extract_text(path: str) -> str:
    texts = []

    with pymupdf.open(path) as doc:
        for page in doc:
            texts.append(page.get_text())

    return "\n".join(texts)