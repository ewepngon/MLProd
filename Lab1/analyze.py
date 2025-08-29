from google import genai
from PIL import Image
import io
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Load API key from environment variable
gemini_api_key = os.getenv('GEMINI_API_KEY')
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY environment variable is not set")

gemini_client = genai.Client(api_key=gemini_api_key)

def get_llm_response(image_data: bytes) -> str:
    """
    Analyze an image using Gemini API and return a text description.
    
    Args:
        image_data: Raw image bytes
        
    Returns:
        str: Text description of the image from Gemini API
    """
    try:
        # Open the image from bytes
        image = Image.open(io.BytesIO(image_data))
        
        # Convert image to base64 for API call
        import base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        # Create the request to Gemini API
        response = gemini_client.models.generate_content(
            model='gemini-1.5-flash',
            contents=[{
                'parts': [
                    {'text': 'Analyze this image and provide a detailed description of what you see.'},
                    {
                        'inline_data': {
                            'mime_type': 'image/png',
                            'data': image_base64
                        }
                    }
                ]
            }]
        )
        
        # Extract and return the text response
        if response.candidates and len(response.candidates) > 0:
            return response.candidates[0].content.parts[0].text
        else:
            return "No response generated from Gemini API"
            
    except Exception as e:
        return f"Error analyzing image: {str(e)}"