"""
A-to-Z Character Adjuster & Transformer
--------------------------------------
Beginner-friendly, fully commented tool to encode/decode text by reversing
letters across the alphabet (A<->Z, B<->Y, ...). Numbers/punctuation stay as-is.

Run: python character_adjuster.py
"""

import os
import sys
import time
import itertools
from typing import Dict, Callable


# ---------------------------- Core Transform Logic ---------------------------- #
def reverse_char(ch: str) -> str:
    """
    Reverse a single character across the alphabet.
    - Uppercase stays uppercase; lowercase stays lowercase.
    - Non-letters (digits, punctuation, spaces) are returned unchanged.
    """
    if "A" <= ch <= "Z":
        # Convert 'A'..'Z' to 0..25, mirror it, convert back to char.
        return chr(ord("Z") - (ord(ch) - ord("A")))
    if "a" <= ch <= "z":
        return chr(ord("z") - (ord(ch) - ord("a")))
    return ch  # Leave numbers, punctuation, spaces untouched.


def reverse_string(text: str) -> str:
    """
    Apply reverse_char to every character in the string.
    """
    return "".join(reverse_char(c) for c in text)


# ------------------------------ Animation Helpers ----------------------------- #
def animate_text(text: str, delay: float = 0.02) -> None:
    """
    Typing animation effect: prints one character at a time.
    """
    for ch in text:
        print(ch, end="", flush=True)
        time.sleep(delay)
    print()


def loading_animation(duration: float = 1.2, fps: int = 10) -> None:
    """
    Simple spinner to indicate work in progress.
    """
    frames = "|/-\\"
    end_time = time.time() + duration
    for frame in itertools.cycle(frames):
        if time.time() > end_time:
            break
        print(f"\rLoading {frame}", end="", flush=True)
        time.sleep(1 / fps)
    print("\rLoading done!   ")


def box_output(text: str) -> None:
    """
    Render text inside a simple ASCII border box.
    """
    lines = text.splitlines() or [""]
    width = max(len(line) for line in lines)
    border = "+" + "-" * (width + 2) + "+"
    print(border)
    for line in lines:
        print(f"| {line.ljust(width)} |")
    print(border)


# ----------------------------- Mapping / Display ------------------------------ #
def build_mapping() -> Dict[str, str]:
    """
    Build a dictionary mapping each letter (both cases) to its reversed partner.
    """
    mapping = {}
    for upper in (chr(c) for c in range(ord("A"), ord("Z") + 1)):
        lower = upper.lower()
        mapping[upper] = reverse_char(upper)
        mapping[lower] = reverse_char(lower)
    return mapping


def show_mapping() -> None:
    """
    Display the A<->Z mapping table in a friendly format.
    """
    mapping = build_mapping()
    rows = []
    for upper in (chr(c) for c in range(ord("A"), ord("Z") + 1)):
        lower = upper.lower()
        rows.append(f"{upper} ↔ {mapping[upper]}    {lower} ↔ {mapping[lower]}")
    box_output("\n".join(rows))


# ------------------------------ User Interactions ----------------------------- #
def step_by_step_transform(text: str) -> str:
    """
    Show each character transformation step for clarity; return final result.
    """
    result_chars = []
    print("\nStep-by-step transformation:")
    for idx, ch in enumerate(text, start=1):
        transformed = reverse_char(ch)
        result_chars.append(transformed)
        print(f"{idx:02d}. '{ch}' -> '{transformed}'")
    final = "".join(result_chars)
    print(f"\nFinal result: {final}")
    return final


def handle_encode_decode(action: str) -> None:
    """
    Handle both encode and decode (symmetrical) operations.
    """
    prompt = "Enter text to encode: " if action == "encode" else "Enter text to decode: "
    user_input = input(prompt)
    loading_animation()
    final = step_by_step_transform(user_input)
    print()
    box_output(final)
    print()
    animate_text("Done!")


def clear_screen() -> None:
    """
    Clear terminal screen for readability (best-effort).
    """
    os.system("cls" if os.name == "nt" else "clear")


def main_menu() -> None:
    """
    Display the menu loop and route user choices.
    """
    actions: Dict[str, Callable[[], None]] = {
        "1": lambda: handle_encode_decode("encode"),
        "2": lambda: handle_encode_decode("decode"),
        "3": show_mapping,
        "4": lambda: sys.exit(0),
    }

    while True:
        print("=" * 50)
        print(" A-to-Z Character Adjuster & Transformer ")
        print("=" * 50)
        print("1. Encode text")
        print("2. Decode text")
        print("3. Show character mapping table")
        print("4. Exit")
        choice = input("Choose an option (1-4): ").strip()
        clear_screen()
        action = actions.get(choice)
        if action:
            action()
        else:
            animate_text("Invalid choice, please try again.", delay=0.01)


# ------------------------------- Script Entrypoint ----------------------------- #
if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\nGoodbye!")

