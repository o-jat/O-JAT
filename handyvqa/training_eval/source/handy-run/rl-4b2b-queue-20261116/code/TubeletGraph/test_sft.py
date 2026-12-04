import argparse
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

def main():
    parser = argparse.ArgumentParser(description="Inference testing for fine-tuned Qwen3-VL")
    parser.add_argument("--model_id", type=str, required=True, help="Hugging Face repo ID of your trained model")
    parser.add_argument("--hf_token", type=str, required=True, help="Hugging Face access token")
    args = parser.parse_args()

    print(f"Loading processor from {args.model_id}...")
    processor = AutoProcessor.from_pretrained(args.model_id, token=args.hf_token)
    
    print(f"Loading model from {args.model_id} (bfloat16)...")
    # For inference, we can safely use device_map="auto" to spread the model across available GPUs
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=args.hf_token
    )
    
    # 1. Define the test prompt in standard chat message format
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "who are you?"}]}
    ]
    
    # 2. Format the prompt for generation
    # add_generation_prompt=True ensures the model knows it is its turn to speak
    text = processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    # Extract any vision info (none in this specific prompt, but keeps the pipeline standard)
    image_inputs, video_inputs = process_vision_info(messages)
    
    # Prepare the inputs
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    )
    
    # Move inputs to the device where the model is loaded
    inputs = inputs.to(model.device)
    
    print("Generating response...")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=128, # Adjust based on how long you expect the response to be
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )
        
    # 3. Process and print the output
    # We slice out the input prompt tokens so we only decode the model's generated response
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )[0]
    
    print("\n" + "="*50)
    print("USER: who are you?")
    print("-" * 50)
    print(f"QWEN-VL:\n{output_text.strip()}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
    