from google import genai
import os
from stability_sdk import client
import stability_sdk.interfaces.gooseai.generation.generation_pb2 as generation

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

client_gemini = genai.Client(api_key=api_key)

def make_art_prompt(dream_text):
    prompt = (
        "You are an expert at turning dreams into creative, vivid prompts for art generators. "
        "Given a dream description, rewrite it as a short, imaginative prompt suitable for an AI art generator.\n"
        f'Dream: "{dream_text}"\nArt Prompt:'
    )
    response = client_gemini.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text.strip()

def generate_image(art_prompt):
    stability_api_key = os.getenv("STABILITY_API_KEY")
    if not stability_api_key:
        raise ValueError("STABILITY_API_KEY environment variable not set.")

    stability_api = client.StabilityInference(
        key=stability_api_key,
        verbose=True,
    )

    answers = stability_api.generate(
        prompt=art_prompt,
        steps=30,
        width=512,
        height=512,
        samples=1,
        cfg_scale=8.0,
    )
    for resp in answers:
        for artifact in resp.artifacts:
            if artifact.finish_reason == generation.FILTER:
                print("Safety filter triggered. Try a different prompt.")
            if artifact.type == generation.ARTIFACT_IMAGE:
                with open("dream_art.png", "wb") as f:
                    f.write(artifact.binary)
                print("Image saved as dream_art.png")

if __name__ == "__main__":
    dream = input("Describe your dream: ")
    art_prompt = make_art_prompt(dream)
    print("\nArt Generator Prompt:\n", art_prompt)
    generate_image(art_prompt)