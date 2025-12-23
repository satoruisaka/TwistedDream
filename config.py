# config.py
# TwistedDream configuration settings for text and image models,
# TwistedPair distortion, pipeline parameters, and file management.

# File locations
OUTPUT_DIR = "outputs"

# Ollama settings
OLLAMA_URL = "http://localhost:11434/api/generate"

# TwistedPair V2 settings
TWISTEDPAIR_URL = "http://localhost:8001"
TWISTEDPAIR_TIMEOUT = 60

# TwistedPair distortion settings
DISTORTION_MODES = [
    "invert_er",    # Challenge assumptions, expose contradictions
    "so_what_er",   # Ask "why does this matter?"
    "echo_er",      # Amplify core message
    "what_if_er",   # Explore hypotheticals
    "cucumb_er",    # Ground with evidence
    "archiv_er"     # Historical context
]

DISTORTION_TONES = [
    "neutral",      # Balanced, factual
    "technical",    # Precise terminology
    "primal",       # Visceral, direct
    "poetic",       # Metaphorical, evocative
    "satirical"     # Ironic, critical
]


# Default distortion settings
DEFAULT_DISTORTION = {
    "mode": "what_if_er",
    "tone": "primal",
    "gain": 7
}

# Available text models for user to select in the web app
# Make sure these models are downloaded and installed in your Ollama server
AVAILABLE_LLM_MODELS = [
    "qwen3:latest",
    "qwen3:30b",
    "ministral-3:latest",
    "ministral-3:14b",
    "gemma3:27b",
    "gpt-oss:20b",
    "nemotron-3-nano:latest"
]

# Story Styles - Define tone, target audience, and narrative requirements
STORY_STYLES = {
    "whimsical_children": {
        "name": "Whimsical Children's Tale",
        "description": "Gentle, magical stories for young readers",
        "requirements": "2nd grade level English, emotionally warm; avoid scary or dark themes. Use magical settings, funny characters, and surreal logic. End with a gentle interpretive insight.",
        "target_words": 500,
        "mood": "warm, curious, playful"
    },
    "dark_fantasy": {
        "name": "Dark Fantasy",
        "description": "Mysterious and atmospheric fantasy with gothic elements",
        "requirements": "Adult reading level, atmospheric and mysterious. Include shadow, mystery, and moral complexity. Use rich vocabulary and layered symbolism. End with an ambiguous or thought-provoking conclusion.",
        "target_words": 800,
        "mood": "mysterious, eerie, contemplative"
    },
    "scifi_adventure": {
        "name": "Sci-Fi Adventure",
        "description": "Action-packed science fiction with futuristic settings",
        "requirements": "Teen to adult level, fast-paced with technical details. Include futuristic technology, space or advanced civilizations. Focus on action and discovery. End with wonder or revelation.",
        "target_words": 700,
        "mood": "exciting, wonder-filled, dynamic"
    },
    "folklore_myth": {
        "name": "Folklore & Mythology",
        "description": "Timeless tales inspired by ancient myths and legends",
        "requirements": "Timeless, archetypal narrative style. Draw from mythological themes, heroes, and universal truths. Use elevated, poetic language. End with wisdom or moral lesson.",
        "target_words": 600,
        "mood": "epic, timeless, profound"
    },
    "surreal_dreamlike": {
        "name": "Surreal Dreamscape",
        "description": "Abstract, dream-logic narratives with vivid imagery",
        "requirements": "Stream-of-consciousness style with dream logic. Embrace impossibility, strange juxtapositions, and symbolic imagery. No need for conventional plot. End with an emotional or visual impression.",
        "target_words": 500,
        "mood": "strange, fluid, evocative"
    },
    "technical_innovation": {
        "name": "Technical Innovation Roadmap",
        "description": "A forward‑looking narrative that expands ideas into realistic, technically detailed future scenarios.",
        "requirements": "Professional, analytical tone. Include real engineering concepts, market forces, system architecture, and implementation phases. Read like a hybrid of a pitch deck, whitepaper, and speculative case study. End with a strategic insight or future milestone.",
        "target_words": 700,
        "mood": "visionary, analytical, ambitious"
    },
    "sarcastic_satire": {
        "name": "Sarcastic & Satirical",
        "description": "A humorous, sharp‑tongued narrative that twists the user’s prompt into a playful critique.",
        "requirements": "Use irony, exaggeration, and clever commentary. Maintain a light, comedic tone without cruelty. Break the fourth wall when useful. End with a punchline or ironic reversal.",
        "target_words": 500,
        "mood": "witty, irreverent, playful"
    },
    "what_if_speculative": {
        "name": "What‑If Speculative Imagination",
        "description": "A wildly imaginative expansion of the prompt, exploring alternate realities or near‑impossible scenarios.",
        "requirements": "Blend scientific plausibility with bold leaps of imagination. Explore consequences, alternate timelines, or radical transformations. End with a sense of wonder or a mind‑bending twist.",
        "target_words": 600,
        "mood": "expansive, curious, reality‑bending"
    }
}

# Image Styles - Define visual aesthetic, technique, and artistic direction
IMAGE_STYLES = {
    "storybook_illustration": {
        "name": "Classic Storybook",
        "description": "Gentle, whimsical storybook illustrations",
        "style_prompt": "gentle, whimsical, storybook illustration, watercolor style",
        "negative_prompt": "scary, horror, gore, photorealistic, harsh shadows, text overlay",
        "mood": "warm, cozy, nostalgic",
        "palette": "soft twilight pastels, cozy tones"
    },
    "gothic_dark": {
        "name": "Gothic Dark Art",
        "description": "Dramatic, shadowy gothic illustrations",
        "style_prompt": "gothic art, dramatic lighting, dark fantasy illustration, detailed shadows",
        "negative_prompt": "bright colors, cheerful, cartoon, text overlay",
        "mood": "mysterious, dramatic, atmospheric",
        "palette": "deep purples, blacks, moonlight silver, blood red accents"
    },
    "scifi_digital": {
        "name": "Sci-Fi Digital Art",
        "description": "Futuristic digital art with neon and tech elements",
        "style_prompt": "sci-fi digital art, futuristic, neon lighting, cyberpunk aesthetic, detailed technology",
        "negative_prompt": "medieval, fantasy, vintage, text overlay",
        "mood": "futuristic, sleek, high-tech",
        "palette": "neon blues, electric purples, chrome silver, holographic colors"
    },
    "mythic_epic": {
        "name": "Epic Mythology",
        "description": "Grand, classical art inspired by ancient epics",
        "style_prompt": "epic mythology art, classical painting style, heroic composition, golden hour lighting",
        "negative_prompt": "modern, cartoon, minimalist, text overlay",
        "mood": "grand, heroic, timeless",
        "palette": "gold, bronze, earth tones, celestial blues"
    },
    "surreal_abstract": {
        "name": "Surreal Abstract",
        "description": "Dreamlike, abstract surrealism with fluid forms",
        "style_prompt": "surreal abstract art, dreamlike, Salvador Dali inspired, fluid forms, impossible geometry",
        "negative_prompt": "realistic, conventional, literal, text overlay",
        "mood": "otherworldly, fluid, enigmatic",
        "palette": "shifting gradients, unexpected color combinations, iridescent"
    },
    "techno_blueprint": {
        "name": "Futuristic Technical Blueprint",
        "description": "Clean, high‑tech diagrams and concept art blending engineering schematics with futuristic aesthetics.",
        "style_prompt": "futuristic blueprint, technical diagrams, holographic UI, clean digital lines, engineering concept art",
        "negative_prompt": "cartoon, messy, painterly, fantasy, text overlay",
        "mood": "precise, visionary, high‑tech",
        "palette": "neon cyan, blueprint blue, chrome silver, soft white glows"
    },
    "satire_cartoon": {
        "name": "Satirical Cartoon",
        "description": "Playful, exaggerated cartoon illustrations with humorous visual metaphors.",
        "style_prompt": "satirical cartoon, exaggerated expressions, humorous visual metaphors, clean line art",
        "negative_prompt": "realistic, dark, horror, photorealistic, text overlay",
        "mood": "funny, cheeky, lighthearted",
        "palette": "bold primaries, warm neutrals, comic‑style shading"
    },
    "soft_anime_fantasy": {
        "name": "Soft Anime Fantasy",
        "description": "Warm, hand‑painted anime‑inspired illustrations with gentle lighting, expressive characters, and lush natural scenery.",
        "style_prompt": "hand‑painted anime aesthetic, soft watercolor textures, expressive characters, gentle lighting, lush nature backgrounds, whimsical atmosphere",
        "negative_prompt": "realistic, gritty, harsh shadows, horror, text overlay",
        "mood": "warm, nostalgic, magical",
        "palette": "soft greens, warm sunlight golds, pastel blues, natural earth tones"
    }
}

# Default style selections
DEFAULT_STORY_STYLE = "whimsical_children"
DEFAULT_IMAGE_STYLE = "storybook_illustration"

CONFIG = {
    "text_model": { # text model configuration
        "name": "ministral-3:latest", # default model name for OllamaRunner
        "backend": "ollama",
        "parameters": {
            "num_ctx": 32000, # [IMPORTANT] set the context window size high
            "max_tokens": 32000,
            "temperature": 0.7,
            "top_p": 0.9
        }
    },

    "image_model": { # image model configuration
        "name": "sdxl",
        "backend": "diffusers",
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "parameters": {
            "dtype": "float16", # torch dtype
            "num_inference_steps": 30,
            "guidance_scale": 6.5,
            "resolution": (768, 512),
            "seed": 42,
            "negative_prompt": "scary, horror, gore, photorealistic, harsh shadows, text overlay"
        }
    },

    "pipeline": { # pipeline configuration
        "target_words": 500,
        "scenes": 4,
        "style_hint": "gentle, whimsical, storybook illustration",
        "output_dir": OUTPUT_DIR,
        "format": "html"
    }
}