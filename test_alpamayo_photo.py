import sys
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image

def test_scenario(image_path: str, prompt: str = "Explain the driving scenario in this image and what the autonomous vehicle should do."):
    print(f"Loading Alpamayo-R1-10B... (Warning: this requires ~20GB of VRAM in bf16)")
    model_id = "nvidia/Alpamayo-R1-10B"
    
    try:
        # Load model using standard Qwen2-VL architecture
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_id)
    except ImportError:
        print("Error: Please install required packages: pip install transformers accelerate pillow torchvision")
        return
    except Exception as e:
        print(f"Failed to load model: {e}")
        return
        
    print(f"Loading image from {image_path}...")
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # Qwen2-VL prompt format
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    
    # Format the prompt using the chat template
    print("Preparing inputs...")
    try:
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = processor(
            text=[text],
            images=image,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
    except Exception as e:
        print(f"Error processing inputs. You may need qwen_vl_utils: pip install qwen-vl-utils")
        print(f"Details: {e}")
        return
    
    print("Generating reasoning (this might take a moment)...")
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=512)
        
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    print("\n" + "="*50)
    print("ALPAMAYO REASONING OUTPUT:")
    print("="*50)
    print(output_text[0])
    print("="*50 + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_alpamayo_photo.py <path_to_image.jpg>")
        print("Optional: python test_alpamayo_photo.py <path_to_image.jpg> \"Your custom prompt\"")
    else:
        custom_prompt = sys.argv[2] if len(sys.argv) > 2 else "Explain the driving scenario in this image. Specifically look for hazards like blinding lights or confusing lines, and explain what the autonomous vehicle should do."
        test_scenario(sys.argv[1], custom_prompt)
