"""OpenAI-compatible HTTP server powered by local Qwen3.8-27B (transformers).

Serves the subset of the OpenAI Chat Completions API that EmbodiedGen's
GPTclient uses, so the local model can replace the GPT-5.4 agent via:
    export ENDPOINT=http://127.0.0.1:18000/v1
    export API_KEY=local
    export MODEL_NAME=Qwen3.8-27B
    # do NOT set API_VERSION (that would switch to the Azure client)
"""
import argparse
import base64
import io
import os
from pathlib import Path
import time
import uuid

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import jinja2
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

app = FastAPI()

sys_msg = "You are a highly knowledgeable assistant specializing in physics, engineering, and object properties."


class LocalBackend:
    def __init__(self, model_path: str, device: str | None = None):
        self.device = device
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="auto" if device is None else None,
            trust_remote_code=True,
        )
        if self.device is not None:
            self.model.to(self.device)
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )

    def _render(self, system: str, text: str, n_images: int) -> str:
        user_content = [{"type": "text", "text": text}]
        for i in range(n_images):
            user_content.append(
                {"type": "image", "image": f"<|image_{i + 1}|>"}
            )
        msgs = [
            {"role": "system", "content": system or sys_msg},
            {"role": "user", "content": user_content},
        ]
        tpl = jinja2.Template(self.processor.tokenizer.chat_template)
        return tpl.render(
            messages=msgs, add_generation_prompt=True, enable_thinking=False
        )

    def generate(
        self,
        text: str,
        images: list[Image.Image],
        system: str | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        prompt = self._render(system or sys_msg, text, len(images))
        if images:
            inputs = self.processor(
                text=prompt, images=images, return_tensors="pt", padding=True
            )
        else:
            inputs = self.processor(
                text=prompt, return_tensors="pt", padding=True
            )
        inputs = {
            k: (v.to(self.model.device) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }
        gen_kwargs = dict(
            max_new_tokens=max_tokens,
            pad_token_id=self.processor.tokenizer.eos_token_id,
        )
        if temperature is not None and temperature > 0:
            gen_kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=top_p if top_p is not None else 1.0,
            )
        else:
            gen_kwargs["do_sample"] = False
        gen = self.model.generate(**inputs, **gen_kwargs)
        out = gen[0, inputs["input_ids"].shape[-1]:]
        text = self.processor.tokenizer.decode(out, skip_special_tokens=True)
        return text.strip()


def _parse_message_content(content) -> tuple[str, list[Image.Image]]:
    """Return (text, images) from an OpenAI user message content."""
    if isinstance(content, str):
        return content, []
    texts, images = [], []
    for item in content:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "text":
            texts.append(item.get("text", ""))
        elif itype == "image_url":
            url = item.get("image_url", {}).get("url", "")
            images.append(_data_uri_to_image(url))
    return "\n".join(t for t in texts if t), images


def _data_uri_to_image(url: str) -> Image.Image:
    if "," in url and url.startswith("data:"):
        url = url.split(",", 1)[1]
    raw = base64.b64decode(url, validate=True)
    return Image.open(io.BytesIO(raw)).convert("RGB")


backend: LocalBackend | None = None


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": backend is not None}


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {
                "id": "Qwen3.8-27B",
                "object": "model",
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    system = next(
        (m.get("content") for m in messages if m.get("role") == "system"),
        None,
    )
    user_msg = next(
        (m for m in reversed(messages) if m.get("role") == "user"), None
    )
    if user_msg is None:
        return JSONResponse(
            status_code=400, content={"error": "no user message"}
        )
    text, images = _parse_message_content(user_msg.get("content"))
    if not text:
        text = str(user_msg.get("content", ""))

    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
    max_tokens = min(max_tokens, 2048)
    temperature = body.get("temperature")
    top_p = body.get("top_p")

    t0 = time.time()
    try:
        output = backend.generate(
            text, images, system, max_tokens, temperature, top_p
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": {"message": str(e), "type": type(e).__name__}},
        )
    elapsed = time.time() - t0
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "Qwen3.8-27B"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": output},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "elapsed_seconds": round(elapsed, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", str(Path(__file__).resolve().parents[2] / "weights" / "Qwen3.8-27B")))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    global backend
    print(f"Loading model from {args.model} ...", flush=True)
    backend = LocalBackend(args.model, args.device)
    print("Model ready. Serving on", args.host, args.port, flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
