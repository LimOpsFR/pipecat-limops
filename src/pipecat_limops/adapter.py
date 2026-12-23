#
# Copyright (c) 2026, LimOps
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""LimOps Realtime LLM adapter for Pipecat."""

from typing import Any, cast

from pipecat.adapters.llm.services.open_ai_realtime_adapter import OpenAIRealtimeLLMAdapter
from pipecat.processors.aggregators.llm_context import (
    LLMContextMessage,
    LLMSpecificMessage,
    standard_message_text,
)
from pipecat.services.openai.realtime import events


class LimOpsRealtimeLLMAdapter(OpenAIRealtimeLLMAdapter):
    """LLM adapter for the LimOps Realtime API.

    The API follows the OpenAI Realtime protocol: the function calls of a
    context message go in as ``function_call`` items, and their results as
    ``function_call_output`` items, as for OpenAI Realtime.
    """

    @property
    def id_for_llm_specific_messages(self) -> str:
        """Get the identifier used in LLMSpecificMessage instances for LimOps Realtime."""
        return "limops-realtime"

    def _from_universal_context_messages(
        self, universal_context_messages: list[LLMContextMessage]
    ) -> OpenAIRealtimeLLMAdapter.ConvertedMessages:
        messages = list(universal_context_messages)
        system_instruction = None
        # A "system" message that opens the context becomes the session's
        # instructions.
        if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
            self._warn_context_system_message()
            system_instruction = standard_message_text(messages.pop(0)) or None
        return self.ConvertedMessages(
            messages=[item for message in messages for item in self.to_conversation_items(message)],
            system_instruction=system_instruction,
        )

    @staticmethod
    def message_item(text: str, role: str | None) -> events.ConversationItem:
        """Build the message item that carries text in a context message's role.

        Args:
            text: The text of the item.
            role: The role of the context message the text comes from. Any but
                "user" and "assistant" becomes "system".

        Returns:
            The message item.
        """
        item_role = role if role in ("user", "assistant") else "system"
        content_type = "output_text" if item_role == "assistant" else "input_text"
        return events.ConversationItem(
            type="message",
            role=item_role,  # type: ignore[arg-type]
            content=[events.ItemContent(type=content_type, text=text)],
        )

    def to_conversation_items(self, message: LLMContextMessage) -> list[events.ConversationItem]:
        """Convert a context message to the conversation items that carry it.

        A message's text becomes a message item, each function call a
        ``function_call`` item and each result a ``function_call_output`` item. A result that has yet to arrive
        gets no item, and neither does an ``LLMSpecificMessage``.

        Args:
            message: The context message.

        Returns:
            The items, in the order they go into the conversation.
        """
        if isinstance(message, LLMSpecificMessage):
            return []
        msg = cast(dict[str, Any], message)
        text = standard_message_text(message)
        if msg.get("role") == "tool":
            if text == "IN_PROGRESS":
                return []
            return [
                events.ConversationItem(
                    type="function_call_output", call_id=msg["tool_call_id"], output=text
                )
            ]
        items = [self.message_item(text, msg.get("role"))] if text else []
        items.extend(
            events.ConversationItem(
                type="function_call",
                call_id=tool_call["id"],
                name=tool_call["function"]["name"],
                arguments=tool_call["function"]["arguments"],
            )
            for tool_call in msg.get("tool_calls") or []
        )
        return items
