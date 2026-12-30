"""
afono_core.phrase_generator
---------------------------
Deterministic Rule-Based Phrase Generator for AFONO.

SCIENTIFIC SCOPE & LIMITATION NOTE
----------------------------------
This module implements rule-based phrase assembly for the 11 trained AFONO
vocabulary signs:
  Accident, Allergy, Doctor, Hello, Help, Love,
  Money, Pain, Police, Thank_you, Wait.

It is NOT full natural language translation or continuous sequence-to-sequence
ISL translation. It maps verified discrete sign tokens into natural English
phrases using deterministic templates.

Guarantees:
- 100% deterministic (no stochastic sampling, no LLM, no external network APIs).
- Known meaningful combinations produce grammatically natural phrases.
- Unsupported combinations NEVER hallucinate; they fall back to a transparent
  joined token string (e.g. "Hello + Money + Wait").
- Empty inputs safely return ("", "empty").
"""

from typing import List, Tuple, Dict


class PhraseGenerator:
    """
    Deterministic rule-based phrase generator mapping sequences of recognized
    ISL tokens into natural English sentences.
    """

    # -----------------------------------------------------------------------
    # 1-Token Templates
    # -----------------------------------------------------------------------
    SINGLE_TEMPLATES: Dict[str, str] = {
        "Hello": "Hello.",
        "Help": "I need help.",
        "Doctor": "I need a doctor.",
        "Pain": "I am in pain.",
        "Allergy": "I have an allergy.",
        "Police": "Please call the police.",
        "Wait": "Please wait.",
        "Thank_you": "Thank you.",
        "Money": "I need money.",
        "Love": "Love.",
        "Accident": "There was an accident.",
    }

    # -----------------------------------------------------------------------
    # 2-Token Templates (Tuple of exact token sequence)
    # -----------------------------------------------------------------------
    PAIR_TEMPLATES: Dict[Tuple[str, str], str] = {
        ("Hello", "Help"): "Hello. I need help.",
        ("Hello", "Doctor"): "Hello, I need to see the doctor.",
        ("Hello", "Police"): "Hello. Please call the police.",
        ("Hello", "Thank_you"): "Hello, thank you.",
        ("Help", "Doctor"): "I need help from the doctor.",
        ("Help", "Police"): "I need help. Please call the police.",
        ("Help", "Thank_you"): "I need help. Thank you.",
        ("Pain", "Doctor"): "I am in pain. I need the doctor.",
        ("Pain", "Help"): "I am in pain. I need help.",
        ("Pain", "Allergy"): "I am in pain from an allergy.",
        ("Allergy", "Doctor"): "I have an allergy. I need the doctor.",
        ("Allergy", "Help"): "I have an allergy. I need help.",
        ("Accident", "Help"): "There has been an accident. I need help.",
        ("Accident", "Doctor"): "There was an accident. I need a doctor.",
        ("Accident", "Police"): "There has been an accident. Please call the police.",
        ("Thank_you", "Doctor"): "Thank you, doctor.",
        ("Thank_you", "Help"): "Thank you for the help.",
        ("Wait", "Doctor"): "Please wait for the doctor.",
        ("Wait", "Help"): "Please wait. Help is needed.",
        ("Wait", "Police"): "Please wait for the police.",
        ("Money", "Doctor"): "I need money for the doctor.",
        ("Money", "Help"): "I need help with money.",
    }

    # -----------------------------------------------------------------------
    # 3-Token Templates
    # -----------------------------------------------------------------------
    TRIPLET_TEMPLATES: Dict[Tuple[str, str, str], str] = {
        ("Hello", "Help", "Doctor"): "Hello, I need help from the doctor.",
        ("Hello", "Pain", "Doctor"): "Hello. I am in pain. I need a doctor.",
        ("Hello", "Allergy", "Doctor"): "Hello. I have an allergy. I need a doctor.",
        ("Hello", "Accident", "Help"): "Hello. There was an accident. I need help.",
        ("Hello", "Accident", "Police"): "Hello. There was an accident. Please call the police.",
        ("Pain", "Help", "Doctor"): "I am in pain. I need help from the doctor.",
        ("Allergy", "Help", "Doctor"): "I have an allergy. I need help from the doctor.",
        ("Accident", "Help", "Doctor"): "There was an accident. I need help from a doctor.",
        ("Accident", "Help", "Police"): "There was an accident. I need help. Please call the police.",
        ("Help", "Doctor", "Pain"): "I need help from the doctor. I am in pain.",
        ("Thank_you", "Doctor", "Help"): "Thank you doctor for the help.",
        ("Wait", "Doctor", "Help"): "Please wait. The doctor is helping.",
    }

    def __init__(self):
        pass

    def generate(self, tokens: List[str]) -> Tuple[str, str]:
        """
        Generate a natural English phrase from a sequence of recognized tokens.

        Args:
            tokens: List of sign class names, e.g. ["Hello", "Help", "Doctor"].

        Returns:
            phrase: Natural English text or transparent joined fallback.
            method: "template" if matched a known template,
                    "fallback" if unsupported combination,
                    "empty" if tokens list is empty.
        """
        if not tokens:
            return "", "empty"

        # Clean / normalize token strings (strip whitespace)
        clean_tokens = [t.strip() for t in tokens if t and t.strip()]
        if not clean_tokens:
            return "", "empty"

        token_tuple = tuple(clean_tokens)
        n = len(token_tuple)

        # 1. Check exact 3-token templates
        if n == 3 and token_tuple in self.TRIPLET_TEMPLATES:
            return self.TRIPLET_TEMPLATES[token_tuple], "template"

        # 2. Check exact 2-token templates
        if n == 2 and token_tuple in self.PAIR_TEMPLATES:
            return self.PAIR_TEMPLATES[token_tuple], "template"

        # 3. Check exact 1-token templates
        if n == 1:
            tok = token_tuple[0]
            if tok in self.SINGLE_TEMPLATES:
                return self.SINGLE_TEMPLATES[tok], "template"

        # 4. Deterministic composite check for length 3 if pair + single matches
        # E.g. [A, B, C] -> if (A, B) is template and C is template
        if n == 3:
            pair = (token_tuple[0], token_tuple[1])
            third = token_tuple[2]
            if pair in self.PAIR_TEMPLATES and third in self.SINGLE_TEMPLATES:
                phrase = f"{self.PAIR_TEMPLATES[pair]} {self.SINGLE_TEMPLATES[third]}"
                return phrase, "template"

            first = token_tuple[0]
            tail_pair = (token_tuple[1], token_tuple[2])
            if first in self.SINGLE_TEMPLATES and tail_pair in self.PAIR_TEMPLATES:
                phrase = f"{self.SINGLE_TEMPLATES[first]} {self.PAIR_TEMPLATES[tail_pair]}"
                return phrase, "template"

        # 5. Unsupported combination: Transparent fallback
        # DO NOT invent meaning. Return token-joined representation.
        fallback_phrase = " + ".join(clean_tokens)
        return fallback_phrase, "fallback"
