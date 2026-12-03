"""Read text preference pairs and prompts without inventing training examples."""

from collections.abc import Mapping


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Dataset field {field!r} must be a non-empty string.")
    return value.strip()


def _row(sample):
    if not isinstance(sample, Mapping):
        raise ValueError("A training example must be an object with named fields.")
    return sample


def _explicit_prompt(sample):
    for field in ("prompt", "question", "instruction"):
        if field in sample:
            prompt = _text(sample[field], field)
            if field == "instruction" and "input" in sample:
                if not isinstance(sample["input"], str):
                    raise ValueError("Dataset field 'input' must be a string.")
                if sample["input"].strip():
                    prompt += "\n\n" + sample["input"].strip()
            return prompt
    return None


def _hh_parts(value, field):
    transcript = _text(value, field)
    prompt, marker, response = transcript.rpartition("\n\nAssistant:")
    if not marker or not prompt.startswith("Human:"):
        raise ValueError(
            f"Dataset field {field!r} must contain a Human/Assistant conversation "
            "ending in an assistant response, or provide an explicit prompt."
        )
    return _text(prompt, f"{field} prompt"), _text(response, f"{field} response")


def extract_preference_pair(sample):
    """Return prompt/chosen/rejected strings, or fail on an unsupported row.

    Explicit prompt/question/instruction fields take precedence over HH parsing.
    In HH transcripts, only the last assistant turn is the compared response;
    its paragraphs and all preceding conversation turns remain intact.
    Message-list preferences require conversion before reaching this loader.
    """
    sample = _row(sample)
    chosen = _text(sample.get("chosen"), "chosen")
    rejected = _text(sample.get("rejected"), "rejected")
    prompt = _explicit_prompt(sample)
    if prompt is None:
        prompt, chosen = _hh_parts(chosen, "chosen")
        rejected_prompt, rejected = _hh_parts(rejected, "rejected")
        if prompt != rejected_prompt:
            raise ValueError("Chosen and rejected conversations must share the same prompt.")
    else:
        # Some string datasets retain a role prefix on a response alone.
        if chosen.startswith("Assistant:"):
            chosen = _text(chosen[len("Assistant:"):], "chosen")
        if rejected.startswith("Assistant:"):
            rejected = _text(rejected[len("Assistant:"):], "rejected")
    return prompt, chosen, rejected


def extract_prompt(sample):
    """Read an explicit prompt, a text row, or the prefix of an HH transcript."""
    sample = _row(sample)
    prompt = _explicit_prompt(sample)
    if prompt is not None:
        return prompt
    if "text" in sample:
        return _text(sample["text"], "text")
    if "chosen" in sample:
        prompt, _ = _hh_parts(sample["chosen"], "chosen")
        return prompt
    raise ValueError(
        "A prompt example requires a non-empty prompt, question, instruction or "
        "text string, or an HH conversation in chosen."
    )
