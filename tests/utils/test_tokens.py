import pytest
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from neurolens.utils.tokens import first_token, token_texts, word_ids


def _tokenizer(style):
    """Tiny tokenizers that know a few whole words: Mistral style (marker added in front) and GPT-2 style."""
    space = "▁" if style == "sentencepiece" else "Ġ"
    words = ["a", "Paris", "London"]
    pieces = [space] + sorted({c for w in words for c in w}) + [w for w in words if len(w) > 1]
    merges = []
    for w in words:
        for i in range(1, len(w)):
            merges.append((w[:i], w[i]))
            pieces.append(w[:i + 1])
        merges.append((space, w))
        pieces.append(space + w)
    t = Tokenizer(models.BPE({p: i for i, p in enumerate(dict.fromkeys(pieces))}, merges))
    if style == "sentencepiece":
        t.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
        t.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.Fuse(), decoders.Strip(" ", 1, 0)])
    else:
        t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        t.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=t)


@pytest.mark.parametrize("style", ["sentencepiece", "gpt2"])
def test_answers_and_token_strings(style):
    tok = _tokenizer(style)
    ids = tok.encode("a Paris London", add_special_tokens=False)
    assert len(ids) == 3
    assert word_ids(tok, " Paris London") == ids[1:]                     # as in the running text
    assert [first_token(tok, w) for w in (" Paris", " London")] == ids[1:]
    assert token_texts(tok, ids[1:]) == [" Paris", " London"]


def test_plain_encoding_picks_the_same_token_for_every_answer():
    """Why first_token exists: with a Mistral-style tokenizer both answers start with a bare marker."""
    tok = _tokenizer("sentencepiece")
    a, b = (tok.encode(w, add_special_tokens=False)[0] for w in (" Paris", " London"))
    assert a == b and first_token(tok, " Paris") != first_token(tok, " London")