"""Offline-safe helpers for batching Stage1 per-frame relationship queries.

The model sees several images in one request, but every response remains bound
to a request-order image slot. This module intentionally has no model/API deps.
"""
import json
import os

DEFAULT_RELATION_BATCH_SIZE = 5
MAX_RELATION_BATCH_SIZE = 5


def relation_batch_size(value=None):
    """Read the explicit relation batch knob; 1 keeps the legacy single-image path."""
    if value is None:
        value = os.environ.get("STAGE1_RELATION_BATCH", str(DEFAULT_RELATION_BATCH_SIZE))
    try:
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("STAGE1_RELATION_BATCH must be an integer from 1 to 5") from exc
    if not 1 <= size <= MAX_RELATION_BATCH_SIZE:
        raise ValueError("STAGE1_RELATION_BATCH must be an integer from 1 to 5")
    return size


def build_relationship_batch_prompt(frames):
    """Build one prompt from ordered (video frame id, names, original prompt) rows."""
    if not frames:
        raise ValueError("at least one relationship frame is required")

    sections = []
    for image_slot, (frame_idx, object_names, frame_prompt) in enumerate(frames):
        names_json = json.dumps(list(object_names), ensure_ascii=False)
        sections.append(
            f"IMAGE {image_slot} corresponds to source video frame #{frame_idx}.\n"
            f"Only evaluate these objects in this image: {names_json}.\n"
            f"Use this image's original relationship instructions and scene information:\n"
            f"--- BEGIN PROMPT FOR IMAGE {image_slot} ---\n{frame_prompt}\n"
            f"--- END PROMPT FOR IMAGE {image_slot} ---"
        )
    frame_text = "\n\n".join(sections)
    return f"""You are a precise spatial relationship analysis API. The images are attached in the same order as the numbered IMAGE entries below. Analyze every image independently. Never transfer an object's visibility or relationship from one image to another.

{frame_text}

The per-image prompts above define the objects, scene information, and relationship judgment rules for their matching images. Their standalone output-format instructions are replaced by this single outer format. Return ONLY valid JSON, with exactly one entry per image slot, keyed by its IMAGE number. Each entry must contain the relationships for that image:
{{"0": {{"relationships": {{"object_name": "relationship"}}}}, "1": {{"relationships": {{"object_name": "relationship"}}}}}}
Include each requested object in its matching slot and no others. Do not add markdown, explanations, or text outside the JSON."""


def parse_relationship_batch_response(raw, expected_count, extract_json, fix_json):
    """Return relationship payloads in request-image order, or None if unsafe.

    All image slots must be present exactly once. Payloads are returned in slot
    order; callers must zip them with the original request records.
    """
    if not isinstance(raw, str) or expected_count < 1:
        return None
    json_text = extract_json(raw)
    if not isinstance(json_text, str) or not json_text:
        return None
    try:
        result = json.loads(json_text)
    except (json.JSONDecodeError, TypeError):
        try:
            result = json.loads(fix_json(json_text))
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    if not isinstance(result, dict):
        return None
    expected_keys = {str(i) for i in range(expected_count)}
    if set(result) != expected_keys:
        return None

    payloads = []
    for slot in range(expected_count):
        entry = result.get(str(slot))
        if not isinstance(entry, dict):
            return None
        relationships = entry.get("relationships")
        if not isinstance(relationships, (dict, list)) or not relationships:
            return None
        payloads.append(relationships)
    return payloads


def record_relationship_votes(all_votes, frame_corrected, valid_relationships):
    """Apply the existing one-vote-per-corrected-object-per-frame rule."""
    valid = set(valid_relationships)
    for object_name, relationship in frame_corrected.items():
        if relationship in valid:
            all_votes[object_name][relationship] += 1
