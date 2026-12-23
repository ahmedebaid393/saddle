def chunk_text(text: str, *, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split policy Markdown into overlapping paragraph-aware chunks for embedding."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n\n{paragraph}".strip() if tail else paragraph
        else:
            current = paragraph

        while len(current) > chunk_size:
            chunks.append(current[:chunk_size].strip())
            step = max(1, chunk_size - overlap)
            current = current[step:].strip()

    if current:
        chunks.append(current)

    return chunks
