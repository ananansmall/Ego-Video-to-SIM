"""Compatibility shim: legacy QwenClient calls route to SenseNova 6.8."""
from tools.sensenova_client import DEFAULT_MODEL, get_sensenova_client, validate_model


class QwenClient:
    def __init__(self, vlm_checkpoint=None, device="cuda", max_new_tokens=512):
        self.vlm_checkpoint = validate_model(vlm_checkpoint or DEFAULT_MODEL)
        self.max_new_tokens = max_new_tokens
        self.client = get_sensenova_client(self.vlm_checkpoint)

    def query(self, text_prompt, image_paths):
        from src.vlm_logger import vlm_inference
        return vlm_inference(
            list(image_paths or []), self.client, None, text_prompt,
            max_new_tokens=self.max_new_tokens, caller="stage61_urdf_generation",
        )
