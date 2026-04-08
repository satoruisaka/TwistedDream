"""
server.py - FastAPI ASGI Server for TwistedDream

Provides REST API endpoints for:
- Health checks (Ollama + TwistedPair status)
- Story generation with distortion and illustrations
- Gallery of past stories
- Static file serving (HTML, CSS, JS)
"""

import os
from typing import Optional, List
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import traceback
import requests as _http_requests

from config import (
    CONFIG, AVAILABLE_LLM_MODELS, 
    DISTORTION_MODES, DISTORTION_TONES, DEFAULT_DISTORTION,
    STORY_STYLES, IMAGE_STYLES, DEFAULT_STORY_STYLE, DEFAULT_IMAGE_STYLE
)
from model_registry import ModelRegistry
from ollama_runner import OllamaRunner
from twistedpair_client import TwistedPairClient
from story_generator import StoryGenerator

# TwistedCore integration
_TWISTEDCORE_URL = os.getenv("TWISTEDCORE_URL", "http://localhost:8020")


def _notify_twistedcore(event_type: str, session_id: str, source_path: str) -> None:
    """Fire-and-forget POST to TwistedCore /observe. Never raises."""
    try:
        _http_requests.post(
            f"{_TWISTEDCORE_URL}/observe",
            json={
                "source": "TwistedDream",
                "event_type": event_type,
                "session_id": session_id,
                "source_path": source_path,
                "partial": False,
            },
            timeout=1.0,
        )
    except Exception:
        pass  # TwistedCore being down must never affect TwistedDream


# Initialize FastAPI app
app = FastAPI(
    title="TwistedDream",
    description="Illustrated Story Generation with TwistedPair Distortion"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup templates
templates = Jinja2Templates(directory="templates")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Global instances (initialized on startup)
model_registry = None
twistedpair_client = None
story_generator = None


# Pydantic models for request validation
class GenerateStoryRequest(BaseModel):
    dream: str
    elements: List[str]
    text_model: str
    story_style: Optional[str] = None  # Key from STORY_STYLES
    image_style: Optional[str] = None  # Key from IMAGE_STYLES
    use_distortion: bool = True
    distortion_mode: str = "echo_er"
    distortion_tone: str = "neutral"
    distortion_gain: int = 5
    distortion_model: Optional[str] = None
    num_scenes: int = 4
    num_inference_steps: int = 30
    guidance_scale: float = 6.5
    seed: Optional[int] = None


def check_ollama_health() -> bool:
    """Check if Ollama server is running."""
    import requests
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        return response.status_code == 200
    except:
        return False


def get_ollama_models() -> list[str]:
    """Get list of available Ollama models."""
    import requests
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            data = response.json()
            models = [model["name"] for model in data.get("models", [])]
            return models
    except:
        pass
    return []


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    global model_registry, twistedpair_client, story_generator
    
    print("Initializing TwistedDream components...")
    try:
        # Initialize model registry
        model_registry = ModelRegistry()
        
        # Initialize TwistedPair client
        twistedpair_client = TwistedPairClient(verbose=False)
        
        # Initialize story generator
        story_generator = StoryGenerator(
            model_registry=model_registry,
            twistedpair_client=twistedpair_client,
            verbose=True
        )
        
        print("✅ All components initialized successfully")
    
    except Exception as e:
        print(f"❌ Component initialization failed: {e}")
        traceback.print_exc()


# ============================================================================
# Web Routes
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve main web UI."""
    return templates.TemplateResponse(
        "form.html",
        {
            "request": request,
            "models": AVAILABLE_LLM_MODELS,
            "distortion_modes": DISTORTION_MODES,
            "distortion_tones": DISTORTION_TONES,
            "default_distortion": DEFAULT_DISTORTION,
            "story_styles": STORY_STYLES,
            "image_styles": IMAGE_STYLES,
            "default_story_style": DEFAULT_STORY_STYLE,
            "default_image_style": DEFAULT_IMAGE_STYLE
        }
    )


@app.get("/gallery", response_class=HTMLResponse)
async def gallery(request: Request):
    """Display gallery of past stories."""
    output_root = CONFIG["pipeline"]["output_dir"]
    runs = []
    
    if os.path.exists(output_root):
        for folder in sorted(os.listdir(output_root), reverse=True):
            run_path = os.path.join(output_root, folder)
            if os.path.isdir(run_path) and "storybook.html" in os.listdir(run_path):
                runs.append({
                    "name": folder,
                    "link": f"/outputs/{folder}/storybook.html"
                })
    
    return templates.TemplateResponse(
        "gallery.html",
        {"request": request, "runs": runs}
    )


@app.get("/outputs/{run_folder}/{filename}")
async def serve_output(run_folder: str, filename: str):
    """Serve output files."""
    file_path = os.path.join(CONFIG["pipeline"]["output_dir"], run_folder, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path)
    raise HTTPException(status_code=404, detail="File not found")


# ============================================================================
# API Endpoints
# ============================================================================

@app.get('/api/health')
async def health_check():
    """
    Check health of all services.
    
    Returns:
        {
            "status": "healthy" | "degraded",
            "timestamp": ISO timestamp,
            "services": {
                "ollama": {"status": "online" | "offline", "models": [...]},
                "twistedpair": {"status": "online" | "offline"}
            }
        }
    """
    # Check Ollama
    ollama_healthy = check_ollama_health()
    ollama_models = get_ollama_models() if ollama_healthy else []
    
    # Check TwistedPair
    twistedpair_healthy = False
    if twistedpair_client:
        twistedpair_healthy = twistedpair_client.is_healthy()
    
    # Overall status
    overall_status = "healthy" if (ollama_healthy and twistedpair_healthy) else "degraded"
    
    return {
        "status": overall_status,
        "timestamp": datetime.now().isoformat(),
        "services": {
            "ollama": {
                "status": "online" if ollama_healthy else "offline",
                "models": ollama_models
            },
            "twistedpair": {
                "status": "online" if twistedpair_healthy else "offline"
            }
        }
    }


@app.get('/api/config')
async def get_config():
    """
    Get configuration for UI.
    
    Returns:
        {
            "models": [...],
            "distortion": {...},
            "story_styles": {...},
            "image_styles": {...},
            "pipeline": {...}
        }
    """
    return {
        "models": AVAILABLE_LLM_MODELS,
        "distortion": {
            "modes": DISTORTION_MODES,
            "tones": DISTORTION_TONES,
            "default": DEFAULT_DISTORTION
        },
        "story_styles": {
            "styles": STORY_STYLES,
            "default": DEFAULT_STORY_STYLE
        },
        "image_styles": {
            "styles": IMAGE_STYLES,
            "default": DEFAULT_IMAGE_STYLE
        },
        "pipeline": {
            "default_scenes": CONFIG["pipeline"]["scenes"]
        }
    }


@app.post('/api/generate')
async def generate_story(data: GenerateStoryRequest):
    """
    Generate illustrated story with optional distortion.
    
    Request body (validated by GenerateStoryRequest):
        {
            "dream": "User's dream/story prompt",
            "elements": ["element1", "element2", ...],
            "text_model": "qwen3:latest",
            "use_distortion": true,
            "distortion_mode": "echo_er",
            "distortion_tone": "neutral",
            "distortion_gain": 5,
            "distortion_model": "mistral:latest" (optional),
            "num_scenes": 4,
            "num_inference_steps": 30,
            "guidance_scale": 6.5,
            "seed": 42 (optional)
        }
    
    Returns:
        {
            "success": true,
            "run_id": "...",
            "story": "...",
            "distorted_prompt": "..." (if distortion used),
            "scenes": [...],
            "image_paths": [...],
            "storybook_path": "...",
            "metadata": {...}
        }
    """
    try:
        # Validate inputs
        if not data.dream.strip():
            raise HTTPException(status_code=400, detail="Dream prompt is required")
        
        if not data.elements:
            raise HTTPException(status_code=400, detail="At least one core element is required")
        
        # Validate components initialized
        if not story_generator:
            raise HTTPException(
                status_code=500,
                detail="Story generator not initialized. Check server logs."
            )
        
        # Register text model if not already registered
        if model_registry.get_text_model(data.text_model) is None:
            ollama_runner = OllamaRunner(model_name=data.text_model)
            model_registry.register_text_model(data.text_model, ollama_runner.generate)
        
        # Register image model if not already registered
        if model_registry.get_image_model(CONFIG["image_model"]["name"]) is None:
            model_registry.register_image_model(
                CONFIG["image_model"]["name"],
                CONFIG["image_model"]["model_id"],
                CONFIG["image_model"]["parameters"]
            )
        
        # Generate story
        result = story_generator.generate(
            dream_input=data.dream,
            core_elements=data.elements,
            text_model=data.text_model,
            story_style=data.story_style,
            image_style=data.image_style,
            use_distortion=data.use_distortion,
            distortion_mode=data.distortion_mode,
            distortion_tone=data.distortion_tone,
            distortion_gain=data.distortion_gain,
            distortion_model=data.distortion_model,
            num_scenes=data.num_scenes,
            num_inference_steps=data.num_inference_steps,
            guidance_scale=data.guidance_scale,
            seed=data.seed
        )
        
        # Notify TwistedCore using the companion .md file
        _ts = result["metadata"]["timestamp"]
        _md_path = os.path.join(result["output_dir"], f"storybook_{_ts}.md")
        if os.path.exists(_md_path):
            _notify_twistedcore("completion", result["run_id"], os.path.abspath(_md_path))

        return {
            "success": True,
            "run_id": result["run_id"],
            "story": result["story"],
            "distorted_prompt": result.get("distorted_prompt"),
            "scenes": result["scenes"],
            "image_paths": [os.path.basename(p) for p in result["image_paths"]],
            "storybook_url": f"/outputs/{result['run_id']}/storybook.html",
            "metadata": result["metadata"]
        }

    except HTTPException:
        raise
    
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=f"TwistedPair server unavailable: {str(e)}")
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid parameters: {str(e)}")
    
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Story generation failed: {str(e)}")


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == '__main__':
    import uvicorn
    
    print(f"""
╔═══════════════════════════════════════════════════════════╗
║                     TwistedDream Server                   ║
╠═══════════════════════════════════════════════════════════╣
║  Web UI:   http://localhost:5001                          ║
║  API Docs: http://localhost:5001/docs                     ║
║  Health:   http://localhost:5001/api/health               ║
╠═══════════════════════════════════════════════════════════╣
║  Prerequisites:                                           ║
║    • Ollama server running on http://localhost:11434     ║
║    • TwistedPair V2 on http://localhost:8001             ║
║    • CUDA GPU available (for SDXL)                       ║
╚═══════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=5001,
        reload=True
    )
