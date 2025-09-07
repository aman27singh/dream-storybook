import os
import uuid
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from dotenv import load_dotenv
import google.generativeai as genai
import requests
import time
from PIL import Image, ImageDraw, ImageFont
import textwrap

# Load environment variables
load_dotenv(dotenv_path='../.env')

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Configure Google Gemini
google_api_key = os.getenv('GOOGLE_API_KEY')
if google_api_key:
    genai.configure(api_key=google_api_key)
    model = genai.GenerativeModel('gemini-1.5-flash-latest')

# Global variables to store current session data
current_session = {
    'story': None,
    'prompts': None,
    'images': [],
    'session_id': None
}


import re

def extract_attributes(story_idea: str):
    """Extract genre, tone, art style, and audience from the enhanced idea string."""
    genre = tone = art_style = audience = None
    genre_match = re.search(r'Genre: ([^,\)]+)', story_idea, re.IGNORECASE)
    tone_match = re.search(r'Tone: ([^,\)]+)', story_idea, re.IGNORECASE)
    art_style_match = re.search(r'Art Style: ([^,\)]+)', story_idea, re.IGNORECASE)
    audience_match = re.search(r'Audience: ([^,\)]+)', story_idea, re.IGNORECASE)
    if genre_match:
        genre = genre_match.group(1).strip()
    if tone_match:
        tone = tone_match.group(1).strip()
    if art_style_match:
        art_style = art_style_match.group(1).strip()
    if audience_match:
        audience = audience_match.group(1).strip()
    return genre, tone, art_style, audience

def generate_story(story_idea: str) -> dict:
    """
    Takes a string idea and generates a 3-scene story in simple English, with a title, using Google Gemini API.
    Returns a dict with 'title' and 'story'.
    """
    try:
        genre, tone, art_style, audience = extract_attributes(story_idea)
        prompt = f"""
You are a master storyteller. Write a story in three scenes based on this main idea: "{story_idea}".

Requirements:
- Use simple, clear, natural English (avoid complex words or poetic language).
- Give the story a creative, relevant title (return it as 'Title: ...' on the first line).
- Structure:
  - Scene 1: Setup and introduction
  - Scene 2: Conflict and development
  - Scene 3: Resolution and conclusion
- Make the story engaging and easy to follow for all ages.
"""
        if genre:
            prompt += f"\n- Genre: {genre}"
        if tone:
            prompt += f"\n- Tone: {tone}"
        if art_style:
            prompt += f"\n- Art Style: {art_style}"
        if audience:
            prompt += f"\n- Target audience: {audience}"
        prompt += "\n- Write the story as a continuous narrative, with clear scene breaks (e.g., 'Scene 1:', 'Scene 2:', 'Scene 3:')."
        prompt += "\nExample output:\nTitle: The Lost Star\nScene 1: ...\nScene 2: ...\nScene 3: ...\n"
        response = model.generate_content(prompt)
        text = response.text.strip()
        # Extract title
        lines = text.splitlines()
        title = ""
        story_lines = []
        for line in lines:
            if line.lower().startswith('title:'):
                title = line.replace('Title:', '').strip()
            else:
                story_lines.append(line)
        story = '\n'.join(story_lines).strip()
        return {'title': title, 'story': story}
    except Exception as e:
        raise Exception(f"Error generating story: {str(e)}")


def generate_image_prompts_from_story(story_text: str, main_idea: str = "") -> list:
    """
    Takes a full story text and generates three detailed image prompts using Gemini API, referencing the user's main idea.
    """
    try:
        prompt = f"""
You are an expert prompt engineer for AI image generation. Read this story and the user's main idea, and generate three detailed, vivid image prompts—one for each scene.

MAIN IDEA: {main_idea}
STORY:
{story_text}

For each scene, create a visual prompt that:
- Is directly related to the main idea and the specific scene content
- Captures the setting, characters, important objects, mood, and art style
- Uses clear, descriptive, normal English
- Is suitable for AI image generation

Format your response with exactly three prompts separated by ||| (three pipe characters).

Example format:
Prompt for Scene 1|||Prompt for Scene 2|||Prompt for Scene 3
"""
        response = model.generate_content(prompt)
        prompts = response.text.strip().split('|||')
        prompts = [prompt.strip() for prompt in prompts]
        if len(prompts) != 3:
            raise Exception(f"Expected 3 image prompts, but got {len(prompts)}")
        return prompts
    except Exception as e:
        raise Exception(f"Error generating image prompts: {str(e)}")


def generate_image(image_prompt: str, file_path: str) -> bool:
    """
    Generates an image from a text prompt using Segmind API.
    Returns True if successful, False if fallback to placeholder was used.
    """
    try:
        segmind_api_key = os.getenv('SEGMIND_API_KEY')
        if not segmind_api_key:
            raise Exception("SEGMIND_API_KEY not found in environment variables")
        
        url = "https://api.segmind.com/v1/sdxl1.0-txt2img"
        
        headers = {
            "x-api-key": segmind_api_key
        }
        
        payload = {
            "prompt": image_prompt,
            "style": "photographic",
            "samples": 1,
            "scheduler": "dpmpp_2m_sde_karras",
            "base64": False
        }
        
        response = requests.post(url, headers=headers, json=payload)
        
        if response.status_code == 200:
            with open(file_path, 'wb') as f:
                f.write(response.content)
            return True
        else:
            raise Exception(f"API request failed with status {response.status_code}: {response.text}")
            
    except Exception as e:
        print(f"Error generating image: {str(e)}")
        create_placeholder_image(file_path, image_prompt)
        return False


def create_placeholder_image(file_path: str, prompt: str) -> None:
    """
    Creates a simple placeholder image when the API is unavailable.
    """
    try:
        width, height = 800, 450  # 16:9 aspect ratio
        image = Image.new('RGB', (width, height), color=(40, 40, 40))
        draw = ImageDraw.Draw(image)
        
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        except:
            font = ImageFont.load_default()
        
        wrapped_text = textwrap.fill(prompt[:200] + "..." if len(prompt) > 200 else prompt, width=50)
        
        draw.text((20, 20), "Story Scene Image", fill=(255, 255, 255), font=font)
        draw.text((20, 50), "(Generated when API available)", fill=(180, 180, 180), font=font)
        draw.multiline_text((20, 100), wrapped_text, fill=(220, 220, 220), font=font)
        
        image.save(file_path)
        
    except Exception as e:
        print(f"Could not create placeholder image: {e}")


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'Story + Vision Engine API is running'})


@app.route('/api/generate-story', methods=['POST'])
def api_generate_story():
    """Generate a story based on the provided idea"""
    try:
        data = request.get_json()
        if not data or 'story_idea' not in data:
            return jsonify({'error': 'story_idea is required'}), 400
        
        story_idea = data['story_idea']
        
        # Generate new session ID
        session_id = str(uuid.uuid4())
        
        # Generate the story
        story = generate_story(story_idea)
        
        # Update current session
        current_session.update({
            'story': story,
            'prompts': None,
            'images': [],
            'session_id': session_id
        })
        
        return jsonify({
            'success': True,
            'session_id': session_id,
            'story': story,
            'message': 'Story generated successfully'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/generate-images', methods=['POST'])
def api_generate_images():
    """Generate images for the current story"""
    try:
        data = request.get_json()
        session_id = data.get('session_id') if data else None
        
        if not current_session['story']:
            return jsonify({'error': 'No story found. Generate a story first.'}), 400
        
        if session_id and session_id != current_session['session_id']:
            return jsonify({'error': 'Invalid session ID'}), 400
        
        # Generate image prompts
        story = current_session['story']
        prompts = generate_image_prompts_from_story(story)
        current_session['prompts'] = prompts
        
        # Generate images
        images = []
        for i, prompt in enumerate(prompts, 1):
            filename = f"scene_{i}_{current_session['session_id']}.png"
            file_path = os.path.join('images', filename)
            
            success = generate_image(prompt, file_path)
            
            images.append({
                'scene': i,
                'filename': filename,
                'prompt': prompt,
                'generated': success,
                'url': f'/api/image/{filename}'
            })
        
        current_session['images'] = images
        
        return jsonify({
            'success': True,
            'session_id': current_session['session_id'],
            'images': images,
            'message': 'Images generated successfully'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/image/<filename>', methods=['GET'])
def get_image(filename):
    """Serve generated images"""
    try:
        file_path = os.path.join('images', filename)
        if os.path.exists(file_path):
            return send_file(file_path, mimetype='image/png')
        else:
            return jsonify({'error': 'Image not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/session', methods=['GET'])
def get_session():
    """Get current session data"""
    return jsonify({
        'session_id': current_session['session_id'],
        'has_story': bool(current_session['story']),
        'has_images': len(current_session['images']) > 0,
        'story': current_session['story'],
        'images': current_session['images']
    })


@app.route('/api/generate-complete', methods=['POST'])
def api_generate_complete():
    """Generate both story and images in one request, with improved logic and title."""
    try:
        print("CHECKPOINT 1: Received request to /api/generate-complete")
        data = request.get_json()
        print(f"CHECKPOINT 2: request.get_json() -> {data}")
        if not data or 'story_idea' not in data:
            print("CHECKPOINT 3: Missing story_idea in request data")
            return jsonify({'error': 'story_idea is required'}), 400
        story_idea = data['story_idea']
        session_id = str(uuid.uuid4())
        print(f"CHECKPOINT 4: story_idea={story_idea}, session_id={session_id}")
        # Generate the story (returns dict with title and story)
        print("CHECKPOINT 5: Calling generate_story")
        story_obj = generate_story(story_idea)
        print(f"CHECKPOINT 6: generate_story returned -> {story_obj}")
        title = story_obj['title']
        story = story_obj['story']
        # Generate image prompts, referencing the main idea
        print("CHECKPOINT 7: Calling generate_image_prompts_from_story")
        prompts = generate_image_prompts_from_story(story, main_idea=story_idea)
        print(f"CHECKPOINT 8: generate_image_prompts_from_story returned -> {prompts}")
        images = []
        for i, prompt in enumerate(prompts, 1):
            filename = f"scene_{i}_{session_id}.png"
            file_path = os.path.join('images', filename)
            print(f"CHECKPOINT 9: Generating image {i} with prompt: {prompt}")
            success = generate_image(prompt, file_path)
            print(f"CHECKPOINT 10: generate_image returned -> {success}")
            images.append({
                'scene': i,
                'filename': filename,
                'prompt': prompt,
                'generated': success,
                'url': f'/api/image/{filename}'
            })
        print(f"CHECKPOINT 11: All images generated -> {images}")
        current_session.update({
            'story': story,
            'prompts': prompts,
            'images': images,
            'session_id': session_id,
            'title': title
        })
        print("CHECKPOINT 12: Updated current_session")
        return jsonify({
            'success': True,
            'session_id': session_id,
            'title': title,
            'story': story,
            'images': images,
            'message': 'Story and images generated successfully'
        })
    except Exception as e:
        print(f"CHECKPOINT ERROR: {str(e)}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("🚀 Starting Story + Vision Engine API Server...")
    print("📖 Story Generation: Google Gemini")
    print("🎨 Image Generation: Segmind SDXL")
    print("🌐 Frontend Ready: React Compatible")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5002)
