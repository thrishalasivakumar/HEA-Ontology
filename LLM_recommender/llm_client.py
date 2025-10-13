# LLM_recommender/llm_client.py
from llama_cpp import Llama

# Load LLaMA GGUF model from disk
def load_model(model_path, device="cpu"):
    if device not in ["cpu", "cuda"]:
        raise ValueError("Device must be 'cpu' or 'cuda'")
    
    model = Llama(model_path=model_path, n_gpu_layers=0 if device=="cpu" else None)

    return model, None


# Generate an answer with the model while handling context/token limits
def generate_answer(model, tokenizer, prompt, max_new_tokens=256, device="cpu"):
    prompt_chars = len(prompt)
    est_prompt_tokens = max(1, prompt_chars // 5)

    context_window = None
    candidate_attrs = ['n_ctx', 'context_size', 'ctx_size', 'max_ctx', 'n_ctx_size']
    for a in candidate_attrs:
        if hasattr(model, a):
            try:
                context_window = int(getattr(model, a))
                break
            except Exception:
                pass

    if context_window is None and hasattr(model, 'params'):
        try:
            params = getattr(model, 'params')
            if isinstance(params, dict) and 'n_ctx' in params:
                context_window = int(params['n_ctx'])
        except Exception:
            pass

    if context_window is None:
        context_window = 512

    SAFETY_MARGIN = 8
    allowed_prompt_tokens = context_window - max_new_tokens - SAFETY_MARGIN
    if allowed_prompt_tokens <= 16:
        raise ValueError(
            f"Requested max_new_tokens={max_new_tokens} leaves too little room for the prompt given the model context ({context_window}). "
            "Reduce max_new_tokens or use a model with a larger context window."
        )

    if est_prompt_tokens > allowed_prompt_tokens:
        allowed_chars = allowed_prompt_tokens * 5
        prompt = prompt[-allowed_chars:]

    try:
        response = model(prompt, max_tokens=max_new_tokens)
        return response['choices'][0]['text']
    except ValueError as e:
        msg = str(e)
        raise ValueError(
            f"Model context error: {msg}.\n"
            f"Estimated prompt tokens={est_prompt_tokens}, max_new_tokens={max_new_tokens}, model context={context_window}.\n"
            "Suggestions: reduce `max_new_tokens`, shorten the KG/context you pass, or use a model with a larger context window."
        ) from e