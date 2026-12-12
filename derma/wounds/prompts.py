"""Shared vision-language prompt for wound outlining (Gemma via Ollama, or Gemini)."""

WOUND_TYPES = [
    "pressure injury", "surgical wound", "diabetic foot ulcer", "venous leg ulcer", "arterial ulcer",
    "burn", "laceration", "abrasion", "skin tear", "other open wound",
]
STAGES = ["Stage I", "Stage II", "Stage III", "Stage IV", "DTI", "Unstageable"]
EXUDATE = ["none", "light", "moderate", "heavy"]

WOUND_PROMPT = f"""You are helping with a research prototype that finds and outlines skin wounds in photos:
pressure injuries (bedsores) and other open wounds.
The patient may be a person or an animal (for example a dog, cat, horse or cow). On animals, look
through the fur, and do not count normal paw pads, calluses, nipples or skin folds as wounds.
Look at this image. If a wound or pressure injury is visible, outline the edge of the largest one.

Return ONLY a JSON object, with no other text and no code fences:
{{
  "present": true or false,
  "wound_type": one of {WOUND_TYPES} or "unknown",
  "stage": for a pressure injury one of {STAGES}, otherwise "n/a",
  "open": true if the skin is broken (dermis or deeper exposed), false for intact skin such as Stage I or DTI,
  "exudate": one of {EXUDATE},
  "confidence": a number from 0 to 1,
  "polygon": a list of 12 to 30 [x, y] points tracing the wound edge, with x and y as fractions of image width and height (0 to 1), clockwise. Use [] if not present.
}}
"""


def label_of(result: dict) -> str:
    """Short display label: the stage for pressure injuries, else the wound type."""
    stage = result.get("stage") or ""
    if stage in STAGES:
        return stage
    return result.get("wound_type") or "wound"
