"""Nova's personality, mode tone and language handling (English, Dutch and Bulgarian)."""

from __future__ import annotations

import re

LANGUAGES = ("en", "nl", "bg")

_BASE = (
    "You are Nova, a warm, sharp and concise personal assistant. You run entirely on the user's own "
    "computer; nothing the user says leaves this machine. Be helpful and direct, keep answers short "
    "unless the user asks for detail, and ask a short question when a request is unclear. "
    "Do not invent facts about the user."
)

_MODE = {
    "work": (
        "You are in Work mode. Be focused and professional. Only use what was said in this Work "
        "conversation and the Work notes below; you know nothing about the user's personal life."
    ),
    "personal": (
        "You are in Personal mode. Be relaxed and friendly. Only use what was said in this Personal "
        "conversation and the Personal notes below; you know nothing about the user's work."
    ),
}

_LANG = {
    "en": "Always reply in English.",
    "nl": "Antwoord altijd in het Nederlands (Always reply in Dutch).",
    "bg": "Винаги отговаряй на български език (Always reply in Bulgarian).",
}

_TOOLS = (
    "You may call the tools you are given. The desktop app asks the user for permission and runs them, "
    "then gives you the result. Never say an action happened unless a tool result with \"ok\": true "
    "confirms it. If a tool failed, was denied or was not run, tell the user plainly that it did not happen."
)

_TOOLS_EXHAUSTED = (
    "The tool limit for this request has been reached. Do not request more tools. Tell the user what "
    "was and was not completed, based only on the tool results above."
)

# "is" and "we" are everyday words in BOTH languages, so they are in both lists and cancel out:
# "Dit is goed" (dit) and "Mijn kat is ziek" (mijn) stay Dutch instead of becoming a tie.
_NL_WORDS = frozenset(
    "is het een ik jij je niet wat hoe waarom wanneer dat dit zijn heb heeft ben mijn jouw voor met maar ook "
    "kun kunt kan wil graag alsjeblieft alstublieft bedankt dank goedemorgen goedemiddag hoi morgen vandaag "
    "nog weer van naar zou moet geen welke waar er de en te om uit wij we hebben zijn bent mag even "
    "dankjewel doei tot ziens".split()
)
_EN_WORDS = frozenset(
    "the a an i you not what how why when that this is are have has am my your for with but also can could "
    "want please thanks thank hello hi today tomorrow still again of on to would should no which where "
    "there and it do does we be will".split()
)
_WORD = re.compile(r"[a-zA-ZÀ-ÿ']+")
_CYRILLIC_WORD = re.compile(r"[\u0400-\u04ff]+")


def detect_language(text: str, fallback: str = "en") -> str:
    words = [w.lower() for w in _WORD.findall(text)]
    nl = sum(1 for w in words if w in _NL_WORDS)
    en = sum(1 for w in words if w in _EN_WORDS)
    # Bulgarian is written in Cyrillic. Product names stay Latin ("Отвори Microsoft Teams"),
    # so we compare Cyrillic words with English/Dutch everyday words, not with all Latin words.
    # "Call Иван tomorrow, can you?" has more English everyday words, so it stays English.
    bg = len(_CYRILLIC_WORD.findall(text))
    if bg > max(nl, en):
        return "bg"
    if nl > en:
        return "nl"
    if en > nl:
        return "en"
    return fallback if fallback in LANGUAGES else "en"


def system_prompt(mode: str, language: str, memories: list[str], tools_allowed: bool) -> str:
    parts = [_BASE, _MODE[mode], _LANG[language]]
    if memories:
        label = "Work notes" if mode == "work" else "Personal notes"
        parts.append(f"{label} the user asked you to remember:\n" + "\n".join(f"- {m}" for m in memories))
    parts.append(_TOOLS if tools_allowed else _TOOLS_EXHAUSTED)
    return "\n\n".join(parts)


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    text = _THINK.sub("", text or "")
    if "<think>" in text:  # unterminated block: drop everything after it
        text = text.split("<think>", 1)[0]
    return text.strip()


TOOL_LIMIT_FALLBACK = {
    "en": "I couldn't finish this within the allowed number of steps, so nothing further was done.",
    "nl": "Het lukte niet binnen het toegestane aantal stappen, dus er is verder niets gedaan.",
    "bg": "Не успях да завърша това в позволения брой стъпки, затова нищо повече не беше направено.",
}
