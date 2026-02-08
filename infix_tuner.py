import torch
import torch.nn as nn
from transformers import PreTrainedModel, TextStreamer
from transformers.modeling_outputs import CausalLMOutputWithPast
from typing import Optional, Tuple, Union
import os
import json
from safetensors.torch import save_file, load_file

from infix_config import InfixConfig
from utils.chunked_prefill import chunked_prefill

class InfixTuner(PreTrainedModel):
    """
    Wrapper class for in-fix prompt tuning of language models.
    
    This class learns a set of virtual tokens that are inserted between the prompt
    and completion during training. The base model remains frozen, and only the
    virtual token embeddings are updated during training.
    
    Args:
        base_model (PreTrainedModel): The pre-trained language model to wrap (will be frozen)
        num_virtual_tokens (int): Number of virtual tokens to insert between prompt and completion
        hidden_dim (int): Hidden dimension size of the virtual token embeddings
        chunk_size (int, optional): Size of chunks for processing long prompts to reduce memory usage.
            If None, processes entire prompt at once. Default: 512
    """

    _supports_flash_attn = True
    _supports_sdpa = True
    
    def __init__(
        self,
        base_model: PreTrainedModel,
        config: InfixConfig,
    ):
        # Initialize with the base model's config
        super().__init__(base_model.config)
        
        self.model = base_model
        self.config = config

        # Freeze the base model parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Initialize learnable virtual token embeddings
        # Shape: (num_virtual_tokens, hidden_dim)
        self.virtual_token_embeddings = nn.Parameter(
            torch.randn(
                config.num_virtual_tokens,
                config.hidden_dim,
                dtype=self.model.dtype,
                device=self.model.device
            ) * 0.02
        )

    def get_input_embeddings(self):
        """Return the base model's input embeddings."""
        return self.model.get_input_embeddings()
    
    def set_input_embeddings(self, value):
        """Set the base model's input embeddings."""
        self.model.set_input_embeddings(value)
    
    def _get_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Convert input_ids to embeddings using the base model's embedding layer.
        
        Args:
            input_ids: Token IDs of shape (batch_size, seq_len)
            
        Returns:
            Embeddings of shape (batch_size, seq_len, hidden_dim)
        """
        return self.model.get_input_embeddings()(input_ids)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """
        Forward pass with in-fix prompt tuning.
        
        Args:
            prompt_input_ids: Input IDs for the prompt (batch_size, prompt_len)
            prompt_attention_mask: Attention mask for prompt (batch_size, prompt_len)
            completion_input_ids: Input IDs for completion (batch_size, completion_len)
            completion_attention_mask: Attention mask for completion (batch_size, completion_len)
            labels: Labels for language modeling loss (batch_size, completion_len), optional
            return_dict: Whether to return a ModelOutput object
            
        Returns:
            CausalLMOutputWithPast containing loss, logits, and optionally past_key_values
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        # Step 1: Efficiently compute KV cache for the prompt using chunked processing
        # This reduces memory usage for long prompts
        past_key_values = chunked_prefill(
            self.model,
            prompt_input_ids,
            prompt_attention_mask
        )
        
        # Step 2: Get embeddings for the completion tokens
        completion_embeddings = self._get_embeddings(input_ids)
        
        # Step 3: Prepare virtual token embeddings
        # Expand virtual tokens for the batch: (batch_size, num_virtual_tokens, hidden_dim)
        virtual_embeddings = self.virtual_token_embeddings.unsqueeze(0).expand(
            batch_size, -1, -1
        )
        
        # Step 4: Concatenate virtual tokens with completion embeddings
        # Result shape: (batch_size, num_virtual_tokens + completion_len, hidden_dim)
        combined_embeddings = torch.cat([virtual_embeddings, completion_embeddings], dim=1)
        
        # Step 5: Create attention mask for virtual tokens + completion
        # Virtual tokens should attend to everything (including prompt via KV cache)
        virtual_attention_mask = torch.ones(
            batch_size, self.config.num_virtual_tokens, 
            dtype=attention_mask.dtype,
            device=device
        )
        

        combined_attention_mask = torch.cat(
            [prompt_attention_mask, virtual_attention_mask, attention_mask], dim=1
        )
        
        # Step 6: Prepare labels for loss calculation
        # Labels should only apply to the completion part, not virtual tokens
        if labels is not None:
            # Pad labels with -100 for virtual tokens (ignore in loss)
            virtual_labels = torch.full(
                (batch_size, self.config.num_virtual_tokens),
                -100,
                dtype=labels.dtype,
                device=device
            )
            combined_labels = torch.cat([virtual_labels, labels], dim=1)
        else:
            combined_labels = None
        
        # Step 7: Forward pass through the base model with KV cache and embeddings
        outputs = self.model(
            inputs_embeds=combined_embeddings,
            attention_mask=combined_attention_mask,
            past_key_values=past_key_values,
            labels=combined_labels,
            use_cache=False,
            return_dict=True,
        )
        
        if not return_dict:
            return outputs.to_tuple()
        
        return CausalLMOutputWithPast(
            loss=outputs.loss,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def save_pretrained(
        self,
        save_directory: str,
        is_main_process: bool = True,
        **kwargs
    ) -> None:
        """
        Save only the virtual token embeddings (PEFT-like behavior) using safetensors.
        
        This method saves only the learnable parameters (virtual tokens) and metadata,
        not the entire base model. This is memory-efficient and allows easy sharing
        of the learned prompt tuning weights.
        
        Args:
            save_directory: Directory to save the virtual tokens and config
            is_main_process: Whether this is the main process (for distributed training).
                Only the main process should save to avoid race conditions.
            **kwargs: Additional arguments (for compatibility)
        """
        if not is_main_process:
            return
        
        os.makedirs(save_directory, exist_ok=True)
        
        # Save virtual token embeddings using safetensors
        state_dict = {
            "virtual_token_embeddings": self.virtual_token_embeddings.data
        }
        save_file(state_dict, os.path.join(save_directory, "adapter_model.safetensors"))
        
        # Save configuration
        config_dict = {
            "num_virtual_tokens": self.config.num_virtual_tokens,
            "hidden_dim": self.config.hidden_dim,
        }

        with open(os.path.join(save_directory, "adapter_config.json"), "w") as f:
            json.dump(config_dict, f, indent=4)
    
    @classmethod
    def from_pretrained(
        cls,
        pretrained_path: str,
        base_model: PreTrainedModel,
        **kwargs
    ):
        """
        Load virtual token embeddings from a saved directory (PEFT-like behavior).
        
        This method loads only the virtual token embeddings from safetensors and creates
        a new wrapper with the provided base model. The base model should match the one
        used during training.
        
        Args:
            pretrained_model_name_or_path: Path to directory containing saved virtual tokens
            base_model: The base model to wrap (should match the original)
            **kwargs: Additional arguments (for compatibility)
            
        Returns:
            InfixPromptTuningWrapper with loaded virtual tokens
        """
        
        # Load configuration
        config_path = os.path.join(pretrained_path, "adapter_config.json")
        if not os.path.exists(config_path):
            raise ValueError(f"Config file not found at {config_path}")
        
        with open(config_path, "r") as f:
            config_dict = json.load(f)

        config = InfixConfig(
            num_virtual_tokens=config_dict["num_virtual_tokens"],
            hidden_dim=config_dict["hidden_dim"],
        )
        
        # Create wrapper instance
        wrapper = cls(
            base_model=base_model,
            config=config,
        )
        
        # Load virtual token embeddings from safetensors
        safetensors_path = os.path.join(pretrained_path, "adapter_model.safetensors")
        loaded_embeddings = load_file(safetensors_path, device=str(base_model.device))
        
        # Extract the embeddings tensor
        embeddings_tensor = loaded_embeddings["virtual_token_embeddings"]
        
        # Verify shape compatibility
        if embeddings_tensor.shape != wrapper.virtual_token_embeddings.shape:
            raise ValueError(
                f"Shape mismatch: saved embeddings have shape {embeddings_tensor.shape} "
                f"but expected {wrapper.virtual_token_embeddings.shape}"
            )
        
        wrapper.virtual_token_embeddings.data = embeddings_tensor
        
        return wrapper
    
    def generate(
        self,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        max_new_tokens: int = 50,
        streamer: Optional[TextStreamer] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Generate text with in-fix prompt tuning using chunked prefill for efficiency.
        
        Args:
            prompt_input_ids: Input IDs for the prompt (batch_size, prompt_len)
            prompt_attention_mask: Attention mask for prompt (batch_size, prompt_len)
            max_new_tokens: Maximum number of new tokens to generate
            **kwargs: Additional arguments (for compatibility)
            
        Returns:
            Generated token IDs
        """
        batch_size = prompt_input_ids.shape[0]
        if batch_size > 1:
            raise ValueError("TextStreamer only supports batch_size=1.")

        device = self.model.device

        # Compute KV cache for prompt using chunked processing for efficiency
        past_key_values = chunked_prefill(
            self.model,
            prompt_input_ids,
            prompt_attention_mask
        )
        
        # Prepare virtual token embeddings
        virtual_embeddings = self.virtual_token_embeddings.unsqueeze(0)
        
        # Process virtual tokens through the model
        with torch.no_grad():
            virtual_outputs = self.model(
                inputs_embeds=virtual_embeddings,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            updated_past_key_values = virtual_outputs.past_key_values
        
        # Now we can use the standard generate method
        # Start with the last logits from virtual tokens
        next_token_logits = virtual_outputs.logits[:, -1, :]
        next_tokens = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        
        # Simple greedy/sampling generation loop
        generated_tokens = [next_tokens]
        if streamer is not None:
            streamer.put(next_tokens)
        current_past_key_values = updated_past_key_values
        
        for _ in range(max_new_tokens - 1):
            with torch.no_grad():
                outputs = self.model(
                    input_ids=next_tokens,
                    past_key_values=current_past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                next_token_logits = outputs.logits[:, -1, :]
                
                next_tokens = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                generated_tokens.append(next_tokens)
                if streamer is not None:
                    streamer.put(next_tokens)
                current_past_key_values = outputs.past_key_values
                
                # Check for EOS token (simple stopping criterion)
                if hasattr(self.model.config, 'eos_token_id'):
                    eos_token_id = torch.tensor(self.model.config.eos_token_id, device=device, dtype=next_tokens.dtype)
                    if torch.isin(next_tokens, eos_token_id).all():
                        break
        
        return torch.cat(generated_tokens, dim=1)
