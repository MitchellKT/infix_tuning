from typing import List, Dict, Any
from transformers import PreTrainedTokenizer

def preprocess_conversation_dataset(
    examples: Dict[str, List[Any]],
    tokenizer: PreTrainedTokenizer
) -> Dict[str, List[Any]]:
    """
    Preprocess conversational dataset for in-fix prompt tuning.
    
    This function processes batches of examples, separating the conversation (prompt)
    from the assistant response (completion).
    
    Args:
        examples: Dict containing 'input_conversation' and 'assistant_response' lists
        tokenizer: HuggingFace tokenizer
        
    Returns:
        Dict with tokenized prompts and completions
    """
    conversations = examples['input_conversation']
    assistant_responses = examples['assistant_response']
    
    # Prepare outputs
    prompt_input_ids = []
    input_ids = []

    for conversation, response in zip(conversations, assistant_responses):
        # 1. Tokenize prompt (conversation)
        prompt_text = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True
        )
        prompt_encoded = tokenizer(prompt_text)
        prompt_input_ids.append(prompt_encoded.input_ids)

        # 2. Tokenize prompt with completion
        if isinstance(response, str):
            response = {'role': 'assistant', 'content': response}
        elif isinstance(response, list) and len(response) == 1:
            response = response[0]  # Take the first if list
        else:
            raise ValueError("Invalid assistant response format.")
        
        full_conversation = conversation + [response]
        full_text = tokenizer.apply_chat_template(
            full_conversation,
            tokenize=False,
            add_generation_prompt=False
        )
        full_encoded = tokenizer(full_text)

        # 3. Extract completion part
        prompt_length = len(prompt_encoded.input_ids)
        completion_input_ids = full_encoded.input_ids[prompt_length:]
        input_ids.append(completion_input_ids)

    batch = {
        'prompt_input_ids': prompt_input_ids,
        'input_ids': input_ids,
    }
    return batch
