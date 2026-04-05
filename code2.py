import torch
from diffusers import StableDiffusionPipeline

def generate_image(prompt, output_filename="output.png"):
    # 1. Configuration & Device Setup
    model_id = "runwayml/stable-diffusion-v1-5"
    
    # Check if a GPU is available, otherwise fallback to CPU (CPU will be very slow)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 2. Load the Pre-trained Pipeline
    print(f"Loading pre-trained model '{model_id}'...")
    # We use torch.float16 for half-precision to save GPU memory and speed up generation
    # If forcing CPU, use torch.float32
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, 
        torch_dtype=dtype,
        safety_checker=None # Optional: disables the NSFW filter if you encounter false positives
    )
    
    # Move the pipeline to the GPU
    pipe = pipe.to(device)
    
    # Optional: Enable memory efficient attention if you have limited VRAM (< 8GB)
    # pipe.enable_attention_slicing()

    # 3. Generate the Image
    print(f"Generating image for prompt: '{prompt}'...")
    
    # The pipeline returns an object containing a list of generated PIL images
    # We take the first image in the list [0]
    result = pipe(
        prompt,
        num_inference_steps=50, # Higher = better quality but slower (50 is standard)
        guidance_scale=7.5      # How closely to follow the text prompt (7-10 is standard)
    )
    
    image = result.images[0]

    # 4. Save the Image
    image.save(output_filename)
    print(f"Success! Image saved as {output_filename}")

# --- Execute the Code ---
if __name__ == "__main__":
    # Feel free to change this prompt to anything you like!
    my_prompt = "A highly detailed, cinematic painting of a futuristic city with flying cars at sunset, cyberpunk aesthetic"
    
    generate_image(my_prompt, "cyberpunk_city.png")
