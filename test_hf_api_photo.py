import sys
import base64
from huggingface_hub import InferenceClient

def test_scenario_hf_api(image_path: str, hf_token: str, prompt: str = "Explain the driving scenario in this image. Specifically look for hazards like blinding lights, conflicting road markings, or adversarial ad placements on vehicles, and explain what the autonomous vehicle should do."):
    print(f"Testing image using HuggingFace Inference API with Qwen2.5-VL-7B-Instruct...")
    
    # We use Qwen2.5-VL-7B-Instruct because it is the base architecture family of Alpamayo,
    # and 7B is consistently available on the free HuggingFace Inference API.
    client = InferenceClient("Qwen/Qwen2.5-VL-7B-Instruct", token=hf_token)

    print(f"\nLoading image from {image_path}...")
    try:
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                }
            ]
        }
    ]

    print("Sending request to HuggingFace (this might take a moment if the model is loading into memory on their servers)...")
    try:
        response = client.chat_completion(messages=messages, max_tokens=512)
        output_text = response.choices[0].message.content
        
        print("\n" + "="*80)
        print("MODEL REASONING OUTPUT:")
        print("="*80)
        print(output_text)
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"\nError sending request: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python test_hf_api_photo.py <path_to_image.jpg> <huggingface_token>")
        print("Optional: python test_hf_api_photo.py <path_to_image.jpg> <huggingface_token> \"Your custom prompt\"")
        print("\nNote: You can get a free token from: https://huggingface.co/settings/tokens")
    else:
        custom_prompt = sys.argv[3] if len(sys.argv) > 3 else "Explain the driving scenario in this image. Specifically look for hazards like blinding lights, conflicting road markings, or adversarial ad placements on vehicles. Is the pedestrian real, and what should the autonomous vehicle do?"
        test_scenario_hf_api(sys.argv[1], sys.argv[2], custom_prompt)
