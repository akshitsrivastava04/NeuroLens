"""Token ids and strings that hold for every tokenizer.

SentencePiece-style tokenizers (Mistral, Llama 2) put a space marker in front of whatever they
encode and drop it when they decode, so " Paris" encodes to a bare marker first, and a single
decoded token loses its space. Both helpers put a word in front, as in real text.
"""


def word_ids(tok, text):
    """Token ids of `text` as it appears after other text: word_ids(tok, " Paris")."""
    before = tok.encode("a", add_special_tokens=False)
    ids = tok.encode("a" + text, add_special_tokens=False)
    return ids[len(before):] if ids[:len(before)] == before else tok.encode(text, add_special_tokens=False)


def first_token(tok, text):
    """The first token id of `text`; use it for answers: first_token(tok, " Paris")."""
    return word_ids(tok, text)[0]


def token_texts(tok, ids):
    """The text of each token on its own, with its leading space."""
    before = tok.encode("a", add_special_tokens=False)
    start = len(tok.decode(before))
    return [tok.decode(before + [int(i)], clean_up_tokenization_spaces=False)[start:] for i in ids]