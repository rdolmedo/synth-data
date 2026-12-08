from synth.serializers import Qwen4Serializer


def test_tokenize_payload_serializes_structured_tool_arguments():
    serializer = Qwen4Serializer.__new__(Qwen4Serializer)
    serializer.kwargs = {'add_generation_prompt': True, 'reasoning_effort': 'high'}
    arguments = {'path': 'étude', 'line': 17}
    messages = [
        {'role': 'user', 'content': 'Read the file.'},
        {'role': 'assistant', 'content': '', 'reasoning_content': 'Use the tool.', 'tool_calls': [
            {'id': 'call_1', 'type': 'function', 'function': {'name': 'read', 'arguments': arguments}},
            {'id': 'call_2', 'type': 'function', 'function': {'name': 'read', 'arguments': '{"path": "test"}'}},
        ]},
    ]

    payload = serializer.tokenize_payload(messages, {'served_name': 'qwen4-35b-a3b'})

    calls = payload['messages'][1]['tool_calls']
    assert calls[0]['function']['arguments'] == '{"path":"étude","line":17}'
    assert calls[1]['function']['arguments'] == '{"path": "test"}'
    assert messages[1]['tool_calls'][0]['function']['arguments'] == arguments
    assert payload['messages'][1]['reasoning_content'] == 'Use the tool.'
    assert payload['add_generation_prompt'] is True
    assert payload['chat_template_kwargs'] == {'reasoning_effort': 'high'}
