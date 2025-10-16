"""
agent.py -- a simple AI agent powered by OpenAI's Responses API

This module contains a small framework for building an assistant that can converse
with users, call built‑in tools like web search, and execute your own custom
functions.  It demonstrates how to use the Responses API to run an agentic
conversation loop, dispatch function calls, persist small amounts of state, and
hand back answers to the user.

Key features
-------------

* Uses the modern **Responses API**, OpenAI’s successor to Chat Completions.  The
  Responses API combines the simplicity of chat with the tool‑use capabilities
  of the Assistants API.  It supports built‑in tools such as **web search**,
  **file search**, **computer use** and **code interpreter** with a single call
  and is designed for stateful, multi‑turn conversations【132263183709397†L144-L176】.
* Illustrates how to register custom function tools and how the model can call
  those functions when needed.  In this example we implement a calculator,
  simple note taking, and a tiny key‑value store.
* Persists conversation memory to a JSON file on disk so the agent can recall
  facts and notes across runs.  The memory file and model can be configured
  via environment variables.
* Provides a REPL so you can chat with your agent on the command line and see
  tool calling in action.

Before running this script you should install the OpenAI Python library:

    pip install openai

and set your API key via the `OPENAI_API_KEY` environment variable.  If you
want to enable built‑in web search, set `ENABLE_WEB_SEARCH=true` and ensure
your account has access to the web search tool.  Note that using built‑in
tools may incur additional charges according to OpenAI’s pricing.

References
----------
* The Responses API introduces built‑in tools such as web search, file search
  and computer use【132263183709397†L144-L176】, making it easier to build agents.
* You can enable web search in the tools array of a call and the model will
  automatically decide when to search and return citations【943770227415591†screenshot】.
* The official migration guide highlights that Responses is the recommended
  primitive for new projects and supports reasoning models like GPT‑5【659974820764196†screenshot】.
"""

import json
import math
import os
import time
from typing import Any, Dict, List

from openai import OpenAI

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Choose the model to use.  GPT‑5 offers the best reasoning available today but
# you can override it by setting the OPENAI_MODEL environment variable.  See
# OpenAI’s pricing page for cost details.
MODEL = os.getenv("OPENAI_MODEL", "gpt-5")

# File on disk where the agent will store persistent data like notes and facts.
MEMORY_FILE = os.getenv("AGENT_MEMORY_FILE", "agent_memory.json")

# Whether to expose the built‑in web search tool.  Set this environment
# variable to "true" (case‑insensitive) if you have the web search preview
# enabled on your account and would like the agent to use it.  When enabled
# the agent may call the web_search tool to fetch up‑to‑date information【943770227415591†screenshot】.
ENABLE_WEB_SEARCH = os.getenv("ENABLE_WEB_SEARCH", "false").lower() == "true"

# Instantiate the OpenAI client.  Your API key must be available in the
# OPENAI_API_KEY environment variable.  If you’re using a custom base URL or
# organization ID set those here as well.  See https://platform.openai.com/docs
# for details.
client = OpenAI()

# -----------------------------------------------------------------------------
# Persistent memory helpers
# -----------------------------------------------------------------------------

def _load_memory() -> Dict[str, Any]:
    """Load the agent’s persistent memory from disk.

    The memory file contains a dictionary with two keys: "notes" (a list of
    timestamped note objects) and "facts" (a simple key‑value store).  If the
    file does not exist an empty structure is returned.
    """
    if not os.path.exists(MEMORY_FILE):
        return {"notes": [], "facts": {}}
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        # Corrupted file or invalid JSON.  Start fresh.
        return {"notes": [], "facts": {}}


def _save_memory(mem: Dict[str, Any]) -> None:
    """Persist the agent’s memory back to disk."""
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2)

# -----------------------------------------------------------------------------
# Custom tool implementations
# -----------------------------------------------------------------------------

def tool_calculator(expression: str) -> Dict[str, Any]:
    """Evaluate a basic arithmetic expression.

    This calculator supports numbers, parentheses and the operators +, -, *, /,
    %, and **.  It forbids other characters for safety.  If evaluation
    succeeds the result is returned; otherwise an error is reported.

    Parameters
    ----------
    expression : str
        The arithmetic expression to evaluate.  Examples: "2+2", "(3*4)/5".

    Returns
    -------
    dict
        A dictionary with keys "ok" (bool) and either "result" or "error".
    """
    allowed_chars = set("0123456789+-*/(). %")
    if not set(expression) <= allowed_chars:
        return {"ok": False, "error": "unsupported characters in expression"}
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return {"ok": True, "result": result}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def tool_add_note(text: str) -> Dict[str, Any]:
    """Append a note to the agent’s persistent memory.

    Parameters
    ----------
    text : str
        The note text to store.

    Returns
    -------
    dict
        A dictionary with keys "ok" (bool) and "count" (the total number of
        notes stored).
    """
    mem = _load_memory()
    mem.setdefault("notes", []).append({"ts": int(time.time()), "text": text})
    _save_memory(mem)
    return {"ok": True, "count": len(mem.get("notes", []))}


def tool_list_notes(limit: int = 20) -> Dict[str, Any]:
    """Retrieve the most recent notes from the agent’s memory.

    Parameters
    ----------
    limit : int, optional
        The maximum number of notes to return.  Defaults to 20.

    Returns
    -------
    dict
        A dictionary with keys "ok" (bool) and "notes" (a list of note
        objects).  Each note object contains a Unix timestamp and the note
        text.
    """
    mem = _load_memory()
    notes = mem.get("notes", [])
    return {"ok": True, "notes": notes[-limit:]}


def tool_remember(key: str, value: str) -> Dict[str, Any]:
    """Store a key/value fact in memory.

    This helper provides a simple dictionary in which to remember arbitrary
    strings.  If you want more complex indexing or retrieval consider using
    vector databases or the Responses API’s file search tool.

    Parameters
    ----------
    key : str
        The key under which to store the value.
    value : str
        The value to store.

    Returns
    -------
    dict
        A dictionary with keys "ok" (bool) and "facts" (a list of stored keys).
    """
    mem = _load_memory()
    mem.setdefault("facts", {})[key] = value
    _save_memory(mem)
    return {"ok": True, "facts": list(mem.get("facts", {}).keys())}


def tool_recall(key: str) -> Dict[str, Any]:
    """Retrieve a previously stored fact from memory.

    Parameters
    ----------
    key : str
        The key whose value should be retrieved.

    Returns
    -------
    dict
        A dictionary with keys "ok" (bool) and "value" (the stored value, if
        found).
    """
    mem = _load_memory()
    value = mem.get("facts", {}).get(key)
    return {"ok": value is not None, "value": value}

# Mapping from tool names (as exposed to the model) to Python callables.  Any
# function listed here must also have a corresponding JSON schema in TOOLS.
TOOL_IMPLS = {
    "tool_calculator": tool_calculator,
    "tool_add_note": tool_add_note,
    "tool_list_notes": tool_list_notes,
    "tool_remember": tool_remember,
    "tool_recall": tool_recall,
}

# -----------------------------------------------------------------------------
# Tool specifications for the Responses API
# -----------------------------------------------------------------------------
# The model needs to know which tools are available and their JSON schemas.  The
# built‑in tools (web search, file search, computer use, code interpreter) are
# specified by their type alone.  Custom function tools must include a schema
# describing their parameters.
TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "tool_calculator",
            "description": "Evaluate a basic math expression containing numbers and operators like +, -, *, /, % and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The arithmetic expression to evaluate."
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_add_note",
            "description": "Append a note to the agent’s persistent memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The note content to store."
                    }
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_list_notes",
            "description": "List the most recent notes stored in the agent’s memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "The maximum number of notes to return.",
                        "default": 20,
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_remember",
            "description": "Store a key/value pair in the agent’s memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "The key under which to store the value."},
                    "value": {"type": "string", "description": "The value to store."},
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_recall",
            "description": "Retrieve a value from the agent’s memory given its key.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "The key whose value should be retrieved."},
                },
                "required": ["key"],
            },
        },
    },
]

# Optionally include the built‑in web search tool.  When enabled the model can
# execute searches against the live web and produce citations.  This feature is
# available in the Responses API and can be enabled by specifying the tool in
# the array【943770227415591†screenshot】.
if ENABLE_WEB_SEARCH:
    # In JavaScript the type is "web_search", but the Python client accepts the
    # same spec.  Additional options such as domain filters can be provided via
    # optional fields; refer to the official documentation for details.
    TOOLS.append({"type": "web_search"})

# -----------------------------------------------------------------------------
# System prompt
# -----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful AI agent. Think step‑by‑step, decide when to call a tool, "
    "and keep your answers concise. When using the web_search tool, cite the "
    "relevant results inline. Use the calculator for math. Store and recall "
    "facts using the memory tools."
)

# -----------------------------------------------------------------------------
# Conversation loop
# -----------------------------------------------------------------------------

def run_agent(user_message: str, conversation: List[Dict[str, Any]]) -> str:
    """Process a single user message and return the assistant’s reply.

    This function sends the conversation and the new user message to the
    Responses API along with the list of available tools.  If the model
    requests any custom function calls, they are executed locally and the
    results are returned to the model in a second API call.  Built‑in tool
    calls (such as web search) are handled entirely by the API and require
    no additional logic in this client.

    Parameters
    ----------
    user_message : str
        The user’s latest input.
    conversation : list of dict
        The accumulated chat history (excluding system messages).  Each entry
        must be a dictionary with keys "role" and "content".

    Returns
    -------
    str
        The assistant’s textual reply to the user.
    """
    # Construct the full input for the model.  We include the system prompt,
    # prior conversation, and the new user message.  In the Responses API the
    # input field takes a list of messages rather than a single string【64564908251943†screenshot】.
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *conversation,
        {"role": "user", "content": user_message},
    ]

    # Send the request to the Responses API.  tool_choice="auto" instructs
    # the model to decide whether to call any tools.  Setting temperature low
    # helps ensure deterministic behaviour.
    response = client.responses.create(
        model=MODEL,
        input=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.2,
    )

    # Separate the response items into plain messages and tool calls.  The
    # Responses API returns an "output" list where each item has a type.  For
    # custom function tools we handle the call locally; built‑in tools are
    # passed directly to the next API call.
    pending_messages: List[Any] = []  # items to pass back to the model
    tool_results: List[Any] = []      # tool result items to send

    for item in response.output:
        if item.type == "message":
            pending_messages.append(item)
        elif item.type == "tool_call":
            # Custom function calls will have the name of one of our tools.
            name = item.name
            args = item.arguments or {}
            if name in TOOL_IMPLS:
                # Execute the tool locally and capture its result.  The model
                # expects the result as a JSON string with the same id as the
                # tool call.
                result = TOOL_IMPLS[name](**args)
                tool_results.append({
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_call_id": item.id,
                })
            else:
                # Built‑in tool call: forward the call to the model without
                # executing anything locally.  Responses API will handle it in
                # the next turn.
                pending_messages.append(item)

    # If there were any custom tool calls, call the API again with the tool
    # results appended.  The built‑in tool calls in pending_messages will be
    # executed by the API automatically.  Otherwise we can just use the
    # original response’s text output.
    if tool_results:
        follow_messages: List[Any] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *conversation,
            {"role": "user", "content": user_message},
            *pending_messages,
            *tool_results,
        ]
        follow = client.responses.create(
            model=MODEL,
            input=follow_messages,
            temperature=0.2,
        )
        # Extract the assistant’s text from the follow‑up output.  The API
        # conveniently flattens the messages into response.output_text for us.
        final_text = follow.output_text.strip() if follow.output_text else ""
    else:
        final_text = response.output_text.strip() if response.output_text else ""

    # Update the conversation history.  We only include the user and assistant
    # messages here; system messages are supplied at each turn.  Storing the
    # assistant’s reply helps the model maintain context across turns.
    conversation.append({"role": "user", "content": user_message})
    conversation.append({"role": "assistant", "content": final_text})

    return final_text

def main() -> None:
    """Run a simple REPL for interacting with the agent from the terminal."""
    print("Agent ready.  Type your message and press enter (Ctrl+C to exit).\n")
    history: List[Dict[str, str]] = []
    while True:
        try:
            user_message = input("You: ").strip()
            if not user_message:
                continue
            reply = run_agent(user_message, history)
            print(f"Agent: {reply}\n")
        except KeyboardInterrupt:
            print("\nGoodbye.")
            break

if __name__ == "__main__":
    main()
