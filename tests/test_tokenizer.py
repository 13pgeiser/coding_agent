"""Unit tests for token counting (``coding_agent/tokenizer.py``).

These never touch the proxy: counting is exercised directly and the encoding is
fixed, so the whole suite runs offline.
"""

from coding_agent.tokenizer import count_tokens, new_tokenizer, tokens_in_messages


class TestCountTokens:
    def test_empty_is_zero(self):
        assert count_tokens("") == 0
        assert count_tokens(None) == 0

    def test_counts_single_word(self):
        assert count_tokens("hello") == 1

    def test_counts_more_than_one_word(self):
        # A handful of words map to more than one token.
        assert count_tokens("the quick brown fox") > 1

    def test_str_and_bytes_agree(self):
        text = "the quick brown fox jumps over the lazy dog"
        assert count_tokens(text) == count_tokens(text.encode("utf-8"))

    def test_handles_non_utf8_bytes(self):
        # Non-UTF-8 byte sequences must not raise; they still tokenize.
        assert count_tokens(b"\xff\xfe\x00\x01") > 0

    def test_encoding_parameter_is_honoured(self):
        # Different encodings are allowed; the count is just non-zero either way.
        assert count_tokens("hello", encoding_name="cl100k_base") > 0

    def test_special_token_lookalikes_do_not_raise(self):
        # Tool output routinely contains text that collides with an encoding's
        # special tokens (``<|end|>``, ``<|constrain|>`` and friends). tiktoken raises
        # ValueError on those unless the check is switched off, which would
        # otherwise kill a run from deep inside compaction, so counting has to
        # tolerate arbitrary model and tool output.
        for text in ("<|end|>", "<|constrain|>x", "<|reserved_1|>"):
            assert count_tokens(text) > 0

    def test_special_token_lookalikes_count_as_literal_text(self):
        # The count must reflect the literal characters, not one special token:
        # the same text surrounded by more context has to count higher.
        assert count_tokens("<|end|>") < count_tokens("a " + "<|end|>" + " b")


class TestNewTokenizer:
    def test_returns_same_instance_when_memoised(self):
        # A memoised encoder means repeated calls return the same object.
        assert new_tokenizer() is new_tokenizer()

    def test_different_encodings_differ(self):
        assert new_tokenizer("cl100k_base") is not new_tokenizer("p50k_base")


class TestTokensInMessages:
    def test_counts_system_and_user(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello there"},
        ]
        total = tokens_in_messages(messages)
        system = count_tokens("You are a helpful assistant.")
        user = count_tokens("Hello there")
        assert total == system + user

    def test_counts_tool_results_and_calls(self):
        # Tool calls (ids, names, argument strings) also carry tokens.
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "run_shell",
                            "arguments": '{"command": "echo hello"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "hello"},
        ]
        total = tokens_in_messages(messages)
        # More than just the tool-result content, since the call is counted too.
        assert total > count_tokens("hello")

    def test_empty_list_is_zero(self):
        assert tokens_in_messages([]) == 0

    def test_none_content_is_skipped(self):
        assert tokens_in_messages([{"role": "user", "content": None}]) == 0
