def fertility(token_ids: list[int], text: str) -> float:
    """Tokens per Unicode code point; compare with a fixed normalization protocol."""
    return len(token_ids) / len(text) if text else 0.0


def bytes_per_token(token_ids: list[int], text: str) -> float:
    """UTF-8 bytes per token, a tokenizer compression diagnostic."""
    return len(text.encode("utf-8")) / len(token_ids) if token_ids else 0.0
