"""Retain a token-limited specialist description without inventing its ending."""
import json
import re
from TubeletGraph.vlm_response import parse_state_response, loads


def parse_specialist_response(raw, *, token_limit_reached=False):
    try:
        value = parse_state_response(raw)
    except ValueError:
        if not token_limit_reached:
            raise
    else:
        if token_limit_reached and isinstance(value, dict):
            value = dict(value, evidence_complete=False, truncated=True)
        return value
    text = raw.strip()
    if text.startswith('<think>'):
        end = text.find('</think>')
        if end < 0:
            raise ValueError('Truncated reasoning contains no specialist description')
        text = text[end + len('</think>'):].lstrip()
    for _ in range(3):
        if text.startswith(('<state>', '<answer>')):
            text = text.split('>', 1)[1].lstrip()
        elif text.startswith('```'):
            header, sep, rest = text.partition('\n')
            if not sep or header not in ('```', '```json', '```text'):
                break
            text = rest.lstrip()
        else:
            break
    if not text or text.startswith('<think>'):
        raise ValueError('No specialist description before the token limit')
    events = []
    match = re.match(r'\{\s*"state_changes"\s*:\s*\[', text)
    if match:
        offset = match.end()
        decoder = json.JSONDecoder()
        while True:
            while offset < len(text) and text[offset].isspace():
                offset += 1
            try:
                _, end = decoder.raw_decode(text, offset)
                event = loads(text[offset:end])
            except (ValueError, RecursionError):
                break
            if not isinstance(event, dict) or not event:
                break
            events.append(event)
            offset = end
            while offset < len(text) and text[offset].isspace():
                offset += 1
            if offset >= len(text) or text[offset] != ',':
                break
            offset += 1
    return dict(state_changes=events, partial_description=text,
                evidence_complete=False, truncated=True,
                recovery='verbatim_prefix_and_complete_events_only')
