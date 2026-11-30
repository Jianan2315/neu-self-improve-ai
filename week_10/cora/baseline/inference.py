"""Pinned Qwen loading and EOS-aware token trimming, reused from Week 09."""


def load_model(job):
    from importlib.metadata import version
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    versions = {name: version(name) for name in ("torch", "transformers", "accelerate")}
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(job["model_id"], revision=job["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        job["model_id"], revision=job["revision"], torch_dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="sdpa",
    ).eval()
    model.requires_grad_(False)
    torch.cuda.synchronize()
    return model, tokenizer, versions



def trim_generated_tokens(tokens, eos_ids):
    """Include the first EOS in the count; exclude subsequent batch padding."""
    for index, token in enumerate(tokens):
        if token in eos_ids:
            return tokens[:index + 1], 'eos'
    return tokens, 'length'

