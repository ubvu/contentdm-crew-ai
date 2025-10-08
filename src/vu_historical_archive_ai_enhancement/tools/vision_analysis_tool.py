from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Optional, Dict, List, Any
import requests
import json
import base64
import time
import os

class VisionAnalysisRequest(BaseModel):
    """Input schema for Vision Analysis Tool."""
    image_url: str = Field(..., description="Primary image URL to analyze")
    thumbnail_url: Optional[str] = Field(None, description="Optional fallback thumbnail URL")
    description_prompt: Optional[str] = Field(
        "Analyze this image and provide a detailed description of what you see.", 
        description="Custom prompt for vision analysis"
    )

class VisionAnalysisTool(BaseTool):
    """Enhanced tool for image analysis using OpenAI's GPT-4o vision API with comprehensive logging."""

    name: str = "vision_analysis_tool"
    description: str = (
        "Analyzes images using OpenAI's GPT-4o vision API with enhanced logging and fallback handling. "
        "Downloads images to memory first to avoid timeout issues. Provides detailed information about "
        "download attempts, success/failure status, and comprehensive analysis results."
    )
    args_schema: Type[BaseModel] = VisionAnalysisRequest

    def _download_image_to_base64(self, url: str, timeout: int = 15) -> Dict[str, Any]:
        """
        Download image from URL and convert to base64 with detailed logging.
        Returns comprehensive download attempt information.
        """
        attempt_info = {
            "url": url,
            "success": False,
            "error": None,
            "file_size": None,
            "download_time": None,
            "base64_data": None
        }
        
        start_time = time.time()
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.get(url, timeout=timeout, headers=headers, stream=True)
            response.raise_for_status()
            
            # Check content type
            content_type = response.headers.get('content-type', '').lower()
            if not any(img_type in content_type for img_type in ['image/', 'jpeg', 'png', 'gif', 'webp']):
                attempt_info["error"] = f"Invalid content type: {content_type}"
                return attempt_info
            
            # Get image data
            image_data = response.content
            attempt_info["file_size"] = len(image_data)
            attempt_info["download_time"] = round(time.time() - start_time, 3)
            
            # Check file size (OpenAI has a 20MB limit)
            if len(image_data) > 20 * 1024 * 1024:
                attempt_info["error"] = "Image too large (>20MB). Please use a smaller image."
                return attempt_info
            
            # Convert to base64
            base64_data = base64.b64encode(image_data).decode('utf-8')
            
            # Determine format for OpenAI
            format_type = "jpeg"  # default
            if "png" in content_type:
                format_type = "png"
            elif "gif" in content_type:
                format_type = "gif"
            elif "webp" in content_type:
                format_type = "webp"
            
            attempt_info["base64_data"] = f"data:image/{format_type};base64,{base64_data}"
            attempt_info["success"] = True
            
        except requests.exceptions.Timeout:
            attempt_info["error"] = f"Timeout downloading from {url} (timeout: {timeout}s)"
            attempt_info["download_time"] = round(time.time() - start_time, 3)
        except requests.exceptions.RequestException as e:
            attempt_info["error"] = f"Download error from {url}: {str(e)}"
            attempt_info["download_time"] = round(time.time() - start_time, 3)
        except Exception as e:
            attempt_info["error"] = f"Unexpected error processing {url}: {str(e)}"
            attempt_info["download_time"] = round(time.time() - start_time, 3)
        
        return attempt_info

    def _call_openai_vision(self, base64_image: str, prompt: str, model: str = "gpt-4o") -> Dict[str, Any]:
        """Call OpenAI Vision API with base64 image data using the latest model."""
        try:
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                return {"error": "OPENAI_API_KEY environment variable not set"}
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }
            
            payload = {
                "model": model,
                "messages": [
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
                                    "url": base64_image
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 1000
            }
            
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                result["model_used"] = model
                return result
            else:
                return {
                    "error": f"OpenAI API error: {response.status_code} - {response.text}",
                    "model_used": model
                }
                
        except Exception as e:
            return {
                "error": f"Error calling OpenAI API: {str(e)}",
                "model_used": model
            }

    def _run(self, image_url: str, thumbnail_url: Optional[str] = None, 
             description_prompt: Optional[str] = None) -> str:
        """
        Analyze an image using OpenAI's GPT-4o vision API with comprehensive logging.
        """
        if not description_prompt:
            description_prompt = "Analyze this image and provide a detailed description of what you see."
        
        # Initialize result structure
        result = {
            "success": False,
            "analysis": None,
            "download_attempts": [],
            "used_url": None,
            "model_used": "gpt-4o"
        }
        
        # Try primary URL first
        primary_attempt = self._download_image_to_base64(image_url)
        result["download_attempts"].append({
            "url": primary_attempt["url"],
            "success": primary_attempt["success"],
            "error": primary_attempt.get("error"),
            "file_size": primary_attempt.get("file_size"),
            "download_time": primary_attempt.get("download_time")
        })
        
        successful_download = None
        used_url = None
        
        if primary_attempt["success"]:
            successful_download = primary_attempt
            used_url = image_url
        
        # If primary fails and thumbnail is provided, try thumbnail
        if not successful_download and thumbnail_url:
            thumbnail_attempt = self._download_image_to_base64(thumbnail_url)
            result["download_attempts"].append({
                "url": thumbnail_attempt["url"],
                "success": thumbnail_attempt["success"],
                "error": thumbnail_attempt.get("error"),
                "file_size": thumbnail_attempt.get("file_size"),
                "download_time": thumbnail_attempt.get("download_time")
            })
            
            if thumbnail_attempt["success"]:
                successful_download = thumbnail_attempt
                used_url = thumbnail_url
        
        # If all downloads failed, return comprehensive error info
        if not successful_download:
            result["error"] = "Failed to download image from any provided URLs"
            return json.dumps(result, indent=2)
        
        result["used_url"] = used_url
        
        # Call OpenAI Vision API with the successfully downloaded image
        vision_response = self._call_openai_vision(
            successful_download["base64_data"], 
            description_prompt,
            "gpt-4o"
        )
        
        if "error" in vision_response:
            result["error"] = vision_response["error"]
            result["model_used"] = vision_response.get("model_used", "gpt-4o")
        else:
            # Extract the analysis from OpenAI response
            try:
                analysis = vision_response["choices"][0]["message"]["content"]
                result["success"] = True
                result["analysis"] = analysis
                result["model_used"] = vision_response.get("model_used", "gpt-4o")
                result["prompt_used"] = description_prompt
                
                # Add usage information if available
                if "usage" in vision_response:
                    result["token_usage"] = vision_response["usage"]
                    
            except (KeyError, IndexError) as e:
                result["error"] = f"Unexpected OpenAI response format: {str(e)}"
                result["raw_response"] = vision_response
        
        return json.dumps(result, indent=2)