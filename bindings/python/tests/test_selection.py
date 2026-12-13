import json
import pytest
from neptok import Tokenizer


def test_pruned(tmp_path):
    src=tmp_path/"train"
    src.write_text("abxcd\nabcd\nabxcd\nabcd\n")
    t=Tokenizer.train(src,vocab_size=270,min_grapheme_frequency=3)
    assert t.base_vocab_size==4 and t.token_to_id("x") is None
    assert t.token_to_id("abcd") is not None
    assert t.decode(t.encode("abxcd"))=="abxcd"
    assert t.training_stats["early_stop"]
    src.write_text("abxcd\n"*4)
    t=Tokenizer.train(src,vocab_size=270,max_base_graphemes=4)
    assert t.token_to_id("abcd") is None
    assert t.token_to_id("ab") is not None and t.token_to_id("cd") is not None
    assert t.id_to_token(t.encode("x")[0]).kind=="byte"
    for args in [dict(vocab_size=263),dict(vocab_size=270,merges=2),dict(max_input_bytes=3),
                 dict(max_record_bytes=3),dict(min_grapheme_frequency=0)]:
        with pytest.raises(ValueError):
            Tokenizer.train(src,**args)
    src.write_text(json.dumps({"text":"आ\n\nआ"*10000})+"\n")
    t=Tokenizer.train(src,jsonl=True,vocab_size=265)
    assert t.token_to_id("\n") is not None
    assert t.decode(t.encode("आ\n\nआ"))=="आ\n\nआ"
    assert Tokenizer.train(src,jsonl=True,max_base_graphemes=0,vocab_size=259).vocab_size==259
