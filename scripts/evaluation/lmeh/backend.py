"""HF backend with explicit context-overflow errors, including generation requests."""
from lm_eval.models.huggingface import HFLM


def generation_requests(backend, requests):
    from .chat import chat_stops

    requests = chat_stops(requests, hasattr(backend, "instruct_protocol"))
    for request in requests:
        text, options = request.args
        options = {**options, "do_sample": False, "temperature": 0.0}
        options.pop("seed", None)
        options.pop("n", None)
        options.update(num_beams=1, num_return_sequences=1)
        request.arguments = (text, options)
        budget = options.get("max_gen_toks", backend.max_gen_toks)
        if len(backend.tok_encode(text)) + budget > backend.max_length:
            raise ValueError("benchmark prompt + generation budget exceeds MAX_LENGTH; refusing to truncate")
    return requests


class StrictHFLM(HFLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        generation_config = getattr(self.model, "generation_config", None)
        self.checkpoint_max_new_tokens = getattr(generation_config, "max_new_tokens", None)
        if generation_config is not None:
            # HFLM computes a task-specific total max_length for every request.
            # A checkpoint-level max_new_tokens takes precedence over that limit.
            generation_config.max_new_tokens = None

    def _loglikelihood_tokens(self, requests, **kwargs):
        for _, context, continuation in requests:
            if len(context) + len(continuation) - 1 > self.max_length:
                raise ValueError("benchmark context exceeds MAX_LENGTH; refusing to truncate question/few-shot examples")
        return super()._loglikelihood_tokens(requests, **kwargs)

    def generate_until(self, requests, **kwargs):
        return super().generate_until(generation_requests(self, requests), **kwargs)
