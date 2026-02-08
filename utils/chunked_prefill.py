from typing import Optional
import torch
from transformers import DynamicCache

@torch.inference_mode()
def chunked_prefill(
    model,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.LongTensor]=None,
    max_parallel_tokens: int = 2048
) -> DynamicCache:

    bs, _ = input_ids.shape
    chunk_size = max_parallel_tokens // bs

    input_chunks = torch.split(input_ids, chunk_size, dim=-1)

    position_ids = None
    if attention_mask is not None:
        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
    
    # Chunked forward passes
    past_key_values = None
    for chunk_input_ids in input_chunks:
        current_length = past_length + chunk_input_ids.shape[1]
        chunk_attention_mask = attention_mask[:, :current_length] if attention_mask else None
        chunk_cache_position = torch.arange(
            past_length, current_length, dtype=torch.long, device=chunk_input_ids.device
        )
        chunk_position_ids = position_ids[:, past_length: current_length]
        
        # Forward with cache and attention mask
        outputs = model(
            input_ids=chunk_input_ids,
            attention_mask=chunk_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            cache_position=chunk_cache_position,
            position_ids=chunk_position_ids
        )
        past_key_values = outputs.past_key_values
        past_length = current_length

    return past_key_values
