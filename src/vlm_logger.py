"""VLM conversation logging and API-only pipeline inference."""
import json
import os
import time

from tools.sensenova_client import (
    DEFAULT_MODEL, SenseNovaAPIError, SenseNovaClient, get_sensenova_client,
)

_vlm_log_path = None

def set_vlm_log_dir(log_dir: str):
    global _vlm_log_path
    os.makedirs(log_dir, exist_ok=True)
    _vlm_log_path = os.path.join(log_dir, "vlm_conversation.jsonl")

def _log_vlm(caller, prompt, response, client, error=None):
    if not _vlm_log_path:
        return
    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "caller": caller, "model": getattr(client, "model", DEFAULT_MODEL),
        "backend": "sensenova-api", "prompt": prompt, "response": response,
        "request_metadata": getattr(client, "last_response_metadata", {}),
    }
    if error:
        record.update({"status": "failed", "error_class": type(error).__name__,
                       "error_message": str(error)[:1000]})
    else:
        record["status"] = "success"
    with open(_vlm_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def vlm_inference(image, model=None, processor=None, prompt="", max_new_tokens=1024,
                  temperature=0.0, do_sample=False, caller="unknown"):
    """Use fixed SenseNova API; preserve caller prompts and return raw text."""
    if model is not None and not isinstance(model, SenseNovaClient):
        raise SenseNovaAPIError(f"{caller}: local VLM objects are disabled")
    client = model or get_sensenova_client()
    images = list(image) if isinstance(image, (list, tuple)) else [image]
    params = {"max_new_tokens": int(max_new_tokens),
              "answer_only": caller.startswith("stage1_"),
              "temperature": max(float(temperature), 0.01) if do_sample else 0.0}
    try:
        response = client.query_raw(prompt, images=images, params=params)
    except Exception as e:
        _log_vlm(caller, prompt, "", client, error=e)
        if isinstance(e, SenseNovaAPIError):
            raise
        raise SenseNovaAPIError(f"{caller}: SenseNova request failed ({type(e).__name__})") from e
    _log_vlm(caller, prompt, response, client)
    return response
