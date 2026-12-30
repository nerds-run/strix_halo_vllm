"""
title: Token line
description: Shows tokens, speed and context use on every reply. Installed by the osmos_service role.
"""


def line(usage):
    """'1,240 tokens (360 thinking) · 57 tok/s · 12,419 in context', from what the server reported."""
    out = usage.get("output_tokens") or usage.get("completion_tokens")
    if not out:
        return ""
    # A reply that used tools is several model calls: the totals add up, but the
    # speed and the prompt size are the last call's.
    last = usage.get("completion_tokens") or out
    details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    thinking = details.get("reasoning_tokens")
    parts = [f"{out:,} tokens" + (f" ({thinking:,} thinking)" if thinking else "")]
    speed = usage.get("predicted_per_second")
    if speed:
        parts.append(f"{speed:.0f} tok/s" + (" on the last step" if last != out else ""))
    if usage.get("prompt_tokens"):
        parts.append(f"{usage['prompt_tokens'] + last:,} in context")
    return " · ".join(parts)


class Filter:
    async def outlet(self, body, __event_emitter__=None):
        reply = (body.get("messages") or [{}])[-1]
        text = line(reply.get("usage") or {}) if reply.get("role") == "assistant" else ""
        if text and __event_emitter__:
            # a status, not reply text: the model never reads it back
            await __event_emitter__({"type": "status", "data": {"description": text, "done": True}})
        return body
