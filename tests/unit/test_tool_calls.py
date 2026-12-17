# -*- coding: utf-8 -*-

"""Unit tests for tool_calls: Kiro tool names and tool calls a model wrote into its text."""

import json

import pytest

from kiro.tool_calls import (
    InvokeSniffer,
    kiro_tool_name,
    offered_tools,
    restore_tool_names,
    take_back_invoke_calls,
)


BASH = {"type": "function", "function": {"name": "bash", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}}

# As Kiro's Claude models leaked them (opencode session history, 06-16 and 12-09)
LEAKED_WITH_STRAY = ('Indentation is fine.\n\ncall\n<invoke name="bash">\n'
                     '<parameter name="command">ls -la</parameter>\n'
                     '<parameter name="timeout">5000</parameter>\n</invoke>')
LEAKED_IN_WRAPPER = ('Reading the verdict.\n\ncourt\n<function_calls>\n<invoke name="bash">\n'
                     '<parameter name="command">python3 x.py</parameter>\n</invoke>\n</function_calls>\nAfter.')


def calls_of(calls):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]


class TestKiroToolName:
    def test_long_name_is_shortened_the_same_way_each_time(self):
        """
        What it does: Names a tool past Kiro's 64-character limit.
        Goal: the name fits, keeps its head, and is the same on every turn.
        """
        long_name = "mcp__GitHub__check_if_a_repository_is_starred_by_the_authenticated_user"
        name = kiro_tool_name(long_name)
        assert len(name) == 64
        assert name.startswith("mcp__GitHub__check")
        assert kiro_tool_name(long_name) == name

    def test_invalid_characters_are_replaced(self):
        name = kiro_tool_name("server.tool")
        assert "." not in name

    def test_valid_name_is_kept(self):
        assert kiro_tool_name("bash") == "bash"

    def test_restore_puts_back_the_clients_name(self):
        """
        What it does: Restores a call Kiro made under the shortened name.
        Goal: the client gets the tool name it offered.
        """
        long_name = "mcp__GitHub__remove_interaction_restrictions_from_your_public_repositories"
        offered = offered_tools([{"name": long_name, "input_schema": {"type": "object"}}])
        calls = [{"id": "1", "type": "function", "function": {"name": kiro_tool_name(long_name), "arguments": "{}"}}]
        assert restore_tool_names(calls, offered)[0]["function"]["name"] == long_name


class TestTakeBackInvokeCalls:
    @pytest.fixture
    def offered(self):
        return offered_tools([BASH])

    def test_takes_back_a_leaked_call_after_a_stray_word(self, offered):
        """
        What it does: Reads a reply where the model wrote its call as text after "call".
        Goal: the call comes back as a real tool call with typed arguments, the stray word goes.
        """
        text, calls = take_back_invoke_calls(LEAKED_WITH_STRAY, offered)
        assert text == "Indentation is fine.\n\n"
        assert calls_of(calls) == [("bash", {"command": "ls -la", "timeout": 5000})]

    def test_takes_back_a_call_inside_function_calls(self, offered):
        text, calls = take_back_invoke_calls(LEAKED_IN_WRAPPER, offered)
        assert "function_calls" not in text and "court" not in text
        assert text.endswith("After.")
        assert calls_of(calls) == [("bash", {"command": "python3 x.py"})]

    def test_literal_closing_tag_inside_an_argument(self, offered):
        """
        What it does: Reads a call whose argument contains a literal </invoke>.
        Goal: the argument is kept whole rather than cut at it.
        """
        leaked = '\n<invoke name="bash">\n<parameter name="command">echo "</invoke>"</parameter>\n</invoke>'
        _, calls = take_back_invoke_calls(leaked, offered)
        assert calls_of(calls) == [("bash", {"command": 'echo "</invoke>"'})]

    @pytest.mark.parametrize("text", [
        'Use <invoke name="bash"> to call it.',
        '```\n<invoke name="bash">\n<parameter name="command">ls</parameter>\n</invoke>\n```',
        '\n<invoke name="other">\n<parameter name="x">1</parameter>\n</invoke>',
    ])
    def test_leaves_text_that_is_not_a_leaked_call(self, offered, text):
        """
        What it does: Reads a tag mid-sentence, one in a code fence, and one naming an unoffered tool.
        Goal: each stays text; only a line-start block naming an offered tool is a call.
        """
        assert take_back_invoke_calls(text, offered) == (text, [])


class TestInvokeSniffer:
    @pytest.mark.parametrize("text", [
        LEAKED_WITH_STRAY,
        LEAKED_IN_WRAPPER,
        "Hello <code> world\ncalling it later\ncard games",
        '```\n<invoke name="bash">\n<parameter name="command">ls</parameter>\n</invoke>\n```\ndone',
    ])
    @pytest.mark.parametrize("piece", [1, 3, 7, 64])
    def test_streamed_result_matches_the_whole_text(self, text, piece):
        """
        What it does: Streams a reply in pieces of several sizes.
        Goal: the text forwarded and the calls taken back equal those of the whole reply,
        however Kiro splits it.
        """
        offered = offered_tools([BASH])
        sniffer = InvokeSniffer(offered)
        forwarded = "".join(sniffer.feed(text[i:i + piece]) for i in range(0, len(text), piece)) + sniffer.finish()
        expected_text, expected_calls = take_back_invoke_calls(text, offered)
        assert forwarded == expected_text
        assert calls_of(sniffer.calls) == calls_of(expected_calls)

    def test_no_tools_passes_text_through(self):
        sniffer = InvokeSniffer({})
        assert sniffer.feed('\n<invoke name="bash">') == '\n<invoke name="bash">'
        assert sniffer.finish() == ""
