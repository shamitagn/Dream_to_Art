from google import genai
import os

api_key = os.getenv("GEMINI_API_KEY")  # Make sure this environment variable is set

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-2.5-flash", contents="Explain how AI works in a few words"
)
print(response.text)