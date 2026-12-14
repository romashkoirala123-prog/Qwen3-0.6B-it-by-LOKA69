import threading
from typing import Dict, Generator, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


class LocalSafetensorsModel:
    """In-process loader and streamer for a lightweight .safetensors model."""

    def __init__(self, model_path_or_id: str) -> None:
        self.model_path_or_id = model_path_or_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path_or_id,
            dtype=dtype,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()

    def _format_prompt(self, messages: List[Dict[str, str]]) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
        lines.append("Assistant:")
        return "\n\n".join(lines)

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.5,
        max_tokens: int = 256,
    ) -> Generator[str, None, None]:
        prompt = self._format_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        stop_ids = [self.tokenizer.eos_token_id]
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tok_id = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tok_id, int) and tok_id >= 0 and tok_id not in stop_ids:
                stop_ids.append(tok_id)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_kwargs = {
            **inputs,
            "streamer": streamer,
            "tokenizer": self.tokenizer,
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": stop_ids,
            "stop_strings": ["### Instruction:", "### Response:", "\nResponse:"],
            "repetition_penalty": 1.05,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
            gen_kwargs["min_p"] = 0.05

        def _generate() -> None:
            with torch.inference_mode():
                self.model.generate(**gen_kwargs)

        thread = threading.Thread(target=_generate, daemon=True)
        thread.start()
        for token in streamer:
            yield token
        thread.join()