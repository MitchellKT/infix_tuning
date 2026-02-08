from dataclasses import dataclass

import torch
from typing import List, Dict, Any
from transformers import PreTrainedTokenizerBase

@dataclass
class InFixPromptTuningDataCollator:
    """
    Data collator that dynamically pads the inputs for in-fix prompt tuning.
    
    This collator handles batches of examples where each example consists of
    a prompt and a completion. It pads the input IDs and attention masks
    separately for prompts and completions to the maximum lengths in the batch.
    """

    tokenizer: PreTrainedTokenizerBase

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        
        # Pad prompts
        prompt_features = [{"input_ids": f["prompt_input_ids"]} for f in features]
        collated_prompts = self.tokenizer.pad(
            prompt_features,
            padding_side="left",
            padding=True,
            return_tensors="pt"
        )
        collated_prompts = {f"prompt_{k}": v for k, v in collated_prompts.items()}

        # Pad completions
        completion_features = [{"input_ids": f['input_ids']} for f in features]
        collated_completions = self.tokenizer.pad(
            completion_features,
            padding_side="right",
            padding=True,
            return_tensors="pt"
        )

        # Prepare labels for completions
        labels = collated_completions["input_ids"].clone()
        if self.tokenizer.pad_token_id is not None:
            labels[labels == self.tokenizer.pad_token_id] = -100
        collated_completions["labels"] = labels
        
        # Combine into a single batch dict
        batch = {
            **collated_prompts,
            **collated_completions
        }
        
        return batch
