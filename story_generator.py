"""
story_generator.py - Twisted Story Generator for TwistedDream

Combines DreamSprout story generation with TwistedPair distortion.
Generates illustrated stories (4 images) with optional rhetorical distortion.
"""

import os
import datetime
from typing import Optional, Dict, Any, List
from PIL import Image
import torch

from config import CONFIG
from twistedpair_client import TwistedPairClient
from model_registry import ModelRegistry
from ollama_runner import OllamaRunner
from dreamsprout import (
    build_story_prompt,
    generate_story,
    split_scenes,
    compress_scene_for_illustration,
    build_image_prompt,
    render_storybook_html
)


class StoryGenerator:
    """
    Generates illustrated stories with optional TwistedPair distortion.
    """
    
    def __init__(
        self,
        model_registry: ModelRegistry,
        twistedpair_client: Optional[TwistedPairClient] = None,
        verbose: bool = False
    ):
        """
        Initialize story generator.
        
        Args:
            model_registry: Registry containing text and image models
            twistedpair_client: Optional TwistedPair client for distortion
            verbose: Enable debug logging
        """
        self.model_registry = model_registry
        self.twistedpair_client = twistedpair_client
        self.verbose = verbose
        
    def generate(
        self,
        dream_input: str,
        core_elements: List[str],
        text_model: str,
        story_style: str = None,
        image_style: str = None,
        use_distortion: bool = True,
        distortion_mode: str = "echo_er",
        distortion_tone: str = "neutral",
        distortion_gain: int = 5,
        distortion_model: Optional[str] = None,
        num_scenes: int = 4,
        num_inference_steps: int = 30,
        guidance_scale: float = 6.5,
        seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Generate an illustrated story with optional distortion.
        
        Args:
            dream_input: User's dream/story prompt
            core_elements: List of core story elements
            text_model: Ollama model name for story generation
            story_style: Story style key from STORY_STYLES (default: DEFAULT_STORY_STYLE)
            image_style: Image style key from IMAGE_STYLES (default: DEFAULT_IMAGE_STYLE)
            use_distortion: Whether to apply TwistedPair distortion
            distortion_mode: Rhetorical distortion mode
            distortion_tone: Verbal style tone
            distortion_gain: Distortion intensity (1-10)
            distortion_model: Optional Ollama model for distortion
            num_scenes: Number of scenes/images to generate
            num_inference_steps: Image generation steps
            guidance_scale: Image generation guidance
            seed: Random seed for image generation
            
        Returns:
            Dictionary containing:
                - story: Generated story text
                - distorted_prompt: Distorted prompt (if distortion used)
                - scenes: List of scene texts
                - image_paths: List of generated image file paths
                - image_prompts: List of image prompts used
                - metadata: Generation metadata
                - output_dir: Directory containing all outputs
                - storybook_path: Path to generated HTML storybook
        """
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"twisted_story_{timestamp}"
        output_dir = os.path.join(CONFIG["pipeline"]["output_dir"], run_id)
        os.makedirs(output_dir, exist_ok=True)
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"TwistedDream Story Generation")
            print(f"{'='*60}")
            print(f"Dream: {dream_input}")
            print(f"Elements: {', '.join(core_elements)}")
            print(f"Model: {text_model}")
            print(f"Story Style: {story_style or 'default'}")
            print(f"Image Style: {image_style or 'default'}")
            print(f"Distortion: {'Yes' if use_distortion else 'No'}")
        
        # Step 1: Optionally distort the dream prompt
        distorted_prompt = None
        if use_distortion and self.twistedpair_client:
            if self.verbose:
                print(f"\n[1/4] Applying TwistedPair distortion...")
                print(f"  Mode: {distortion_mode}, Tone: {distortion_tone}, Gain: {distortion_gain}")
            
            try:
                result = self.twistedpair_client.distort(
                    text=dream_input,
                    mode=distortion_mode,
                    tone=distortion_tone,
                    gain=distortion_gain,
                    model=distortion_model
                )
                distorted_prompt = result.output
                
                if self.verbose:
                    print(f"  Original: {dream_input}")
                    print(f"  Distorted: {distorted_prompt}")
            
            except Exception as e:
                print(f"⚠️ Distortion failed: {e}. Using original prompt.")
                distorted_prompt = dream_input
        else:
            distorted_prompt = dream_input
        
        # Step 2: Generate story
        if self.verbose:
            print(f"\n[2/4] Generating story...")
        
        text_model_runner = self.model_registry.get_text_model(text_model)
        story = generate_story(text_model_runner, distorted_prompt, core_elements, story_style)
        
        if self.verbose:
            print(f"  Story length: {len(story.split())} words")
        
        # Step 3: Split into scenes and create image prompts
        if self.verbose:
            print(f"\n[3/4] Processing {num_scenes} scenes...")
        
        scenes = split_scenes(story, num_scenes)
        compressed_scenes = [
            compress_scene_for_illustration(scene, text_model_runner, image_style)
            for scene in scenes
        ]
        image_prompts = [build_image_prompt(cs, image_style) for cs in compressed_scenes]
        
        # Step 4: Generate images
        if self.verbose:
            print(f"\n[4/4] Generating {len(image_prompts)} illustrations...")
        
        image_model = self.model_registry.get_image_model(CONFIG["image_model"]["name"])
        image_paths = []
        
        # Check if Compel is available for long prompt support
        use_compel = hasattr(image_model, 'compel') and image_model.compel is not None
        
        if use_compel and self.verbose:
            print(f"  Using Compel for long prompt support (>77 tokens)")
        
        for i, prompt in enumerate(image_prompts, start=1):
            if self.verbose:
                print(f"  Scene {i}/{len(image_prompts)}...")
            
            # Get negative prompt from config
            from config import IMAGE_STYLES, DEFAULT_IMAGE_STYLE
            img_style = image_style or DEFAULT_IMAGE_STYLE
            style_config = IMAGE_STYLES.get(img_style, IMAGE_STYLES[DEFAULT_IMAGE_STYLE])
            negative_prompt = style_config.get('negative_prompt', '')
            
            # Generate image with or without Compel
            if use_compel:
                # Use Compel for long prompt support
                conditioning, pooled = image_model.compel(prompt)
                
                result = image_model(
                    prompt_embeds=conditioning,
                    pooled_prompt_embeds=pooled,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    negative_prompt=negative_prompt,
                    generator=torch.Generator(device=self.model_registry.device).manual_seed(seed) if seed else None
                )
            else:
                # Standard generation (77 token limit)
                result = image_model(
                    prompt=prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    negative_prompt=negative_prompt,
                    generator=torch.Generator(device=self.model_registry.device).manual_seed(seed) if seed else None
                )
            
            img = result.images[0]
            
            path = os.path.join(output_dir, f"scene_{i}.png")
            img.save(path)
            image_paths.append(path)
        
        # Step 5: Render HTML storybook
        if self.verbose:
            print(f"\n[5/5] Rendering storybook HTML...")
        
        html = render_storybook_html(
            title="My Twisted Dream Story",
            story=story,
            image_paths=image_paths,
            text_model=text_model,
            image_model=CONFIG["image_model"]["name"],
            text_prompt=f"{dream_input} (Distorted: {use_distortion})",
            image_prompts=image_prompts,
            timestamp=timestamp
        )
        
        storybook_path = os.path.join(output_dir, "storybook.html")
        with open(storybook_path, "w", encoding="utf-8") as f:
            f.write(html)

        # Write companion Markdown for TwistedCollab indexing
        md_lines = [
            f"# {dream_input}",
            "",
            f"**Timestamp:** {timestamp}  ",
            f"**Text model:** {text_model}  ",
            f"**Image model:** {CONFIG['image_model']['name']}  ",
            f"**Distortion:** {use_distortion}",
            "",
            "## Story",
            "",
            story,
            "",
            "## Image Prompts",
            "",
        ]
        for idx, ip in enumerate(image_prompts, 1):
            md_lines.append(f"**Scene {idx}:** {ip.strip()}")
            md_lines.append("")
        md_path = os.path.join(output_dir, f"storybook_{timestamp}.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))

        # Prepare metadata
        from config import DEFAULT_STORY_STYLE, DEFAULT_IMAGE_STYLE
        
        metadata = {
            "timestamp": timestamp,
            "dream_input": dream_input,
            "core_elements": core_elements,
            "text_model": text_model,
            "image_model": CONFIG["image_model"]["name"],
            "story_style": story_style or DEFAULT_STORY_STYLE,
            "image_style": image_style or DEFAULT_IMAGE_STYLE,
            "distortion_enabled": use_distortion,
            "distortion_mode": distortion_mode if use_distortion else None,
            "distortion_tone": distortion_tone if use_distortion else None,
            "distortion_gain": distortion_gain if use_distortion else None,
            "num_scenes": len(scenes),
            "num_images": len(image_paths),
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed
        }
        
        if self.verbose:
            print(f"\n✅ Story generation complete!")
            print(f"  Output: {output_dir}")
            print(f"  Storybook: {storybook_path}")
        
        return {
            "story": story,
            "distorted_prompt": distorted_prompt if use_distortion else None,
            "scenes": scenes,
            "compressed_scenes": compressed_scenes,
            "image_paths": image_paths,
            "image_prompts": image_prompts,
            "metadata": metadata,
            "output_dir": output_dir,
            "storybook_path": storybook_path,
            "run_id": run_id
        }
