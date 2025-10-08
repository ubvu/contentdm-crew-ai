from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Dict, Any, Optional
import requests
import base64
import json
import time
import os
from urllib.parse import urlparse


class AdvancedOcrToolInput(BaseModel):
    """Input schema for Advanced OCR Tool."""
    image_path_url: str = Field(
        ..., 
        description="The primary image URL to process for OCR"
    )
    thumbnail_url: Optional[str] = Field(
        None, 
        description="Optional fallback thumbnail URL if primary fails"
    )


class AdvancedOcrTool(BaseTool):
    """Advanced OCR tool that extracts text from images with comprehensive error handling and rich output format."""

    name: str = "advanced_ocr_tool"
    description: str = (
        "Extracts text from images using OpenAI's GPT-4o model with robust error handling, "
        "multiple URL fallbacks, format detection, and detailed progress reporting. "
        "Supports JP2, JPG, PNG, GIF, BMP, TIFF, WEBP formats."
    )
    args_schema: Type[BaseModel] = AdvancedOcrToolInput

    def _get_content_type_from_url(self, url: str) -> str:
        """Infer content type from URL extension."""
        parsed_url = urlparse(url.lower())
        path = parsed_url.path
        
        extension_map = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.bmp': 'image/bmp',
            '.tiff': 'image/tiff',
            '.tif': 'image/tiff',
            '.webp': 'image/webp',
            '.jp2': 'image/jp2'
        }
        
        for ext, content_type in extension_map.items():
            if path.endswith(ext):
                return content_type
        
        return 'image/jpeg'  # Default fallback

    def _is_valid_image_format(self, content_type: str, url: str) -> bool:
        """Check if the content type or URL indicates a valid image format."""
        valid_types = [
            'image/jpeg', 'image/jpg', 'image/png', 'image/gif',
            'image/bmp', 'image/tiff', 'image/webp', 'image/jp2'
        ]
        
        # Check content type
        if content_type.lower() in valid_types:
            return True
            
        # Check URL extension for cases with wrong content-type
        if content_type == 'application/octet-stream':
            inferred_type = self._get_content_type_from_url(url)
            return inferred_type in valid_types
            
        return False

    def _download_and_encode_image(self, url: str, url_type: str = "primary") -> Dict[str, Any]:
        """Download image and convert to base64 with detailed logging."""
        print(f"📥 Attempting to download {url_type} image from: {url}")
        
        try:
            start_time = time.time()
            
            # Download with timeout
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=30, stream=True)
            download_time = time.time() - start_time
            
            print(f"⏱️  Download completed in {download_time:.2f} seconds")
            print(f"📊 Response status: {response.status_code}")
            
            if response.status_code != 200:
                return {
                    'success': False,
                    'error': f"HTTP {response.status_code}: Failed to download image",
                    'url': url,
                    'download_time': download_time
                }
            
            content_type = response.headers.get('Content-Type', 'unknown').lower()
            content_length = len(response.content)
            
            print(f"📋 Content-Type: {content_type}")
            print(f"📦 File size: {content_length:,} bytes ({content_length/1024/1024:.2f} MB)")
            
            # Validate image format
            if not self._is_valid_image_format(content_type, url):
                return {
                    'success': False,
                    'error': f"Invalid image format. Content-Type: {content_type}",
                    'url': url,
                    'content_type': content_type,
                    'file_size': content_length,
                    'download_time': download_time
                }
            
            # Handle content-type correction
            if content_type == 'application/octet-stream':
                corrected_type = self._get_content_type_from_url(url)
                print(f"🔧 Corrected content-type from {content_type} to {corrected_type}")
                content_type = corrected_type
            
            # Encode to base64
            print("🔄 Converting image to base64...")
            encode_start = time.time()
            base64_image = base64.b64encode(response.content).decode('utf-8')
            encode_time = time.time() - encode_start
            
            print(f"✅ {url_type.capitalize()} image processed successfully!")
            print(f"🔧 Encoding completed in {encode_time:.2f} seconds")
            
            return {
                'success': True,
                'base64_image': base64_image,
                'content_type': content_type,
                'url': url,
                'file_size': content_length,
                'download_time': download_time,
                'encode_time': encode_time
            }
            
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': "Download timeout (30s limit exceeded)",
                'url': url
            }
        except requests.exceptions.RequestException as e:
            return {
                'success': False,
                'error': f"Network error: {str(e)}",
                'url': url
            }
        except Exception as e:
            return {
                'success': False,
                'error': f"Unexpected error during download: {str(e)}",
                'url': url
            }

    def _perform_ocr_analysis(self, base64_image: str, content_type: str) -> Dict[str, Any]:
        """Perform OCR analysis using OpenAI GPT-4o."""
        print("🤖 Starting OCR analysis with OpenAI GPT-4o...")
        
        try:
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }
            
            payload = {
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Please extract all text from this image. Maintain the original formatting as much as possible. If no text is found, respond with 'No text detected in the image.'"
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{content_type};base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 4000,
                "temperature": 0.1
            }
            
            print("📡 Sending request to OpenAI API...")
            start_time = time.time()
            
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60
            )
            
            api_time = time.time() - start_time
            print(f"⏱️  API response received in {api_time:.2f} seconds")
            
            if response.status_code != 200:
                error_detail = response.text
                return {
                    'success': False,
                    'error': f"OpenAI API error {response.status_code}: {error_detail}",
                    'api_time': api_time
                }
            
            result = response.json()
            
            if 'choices' not in result or not result['choices']:
                return {
                    'success': False,
                    'error': "No response from OpenAI API",
                    'api_time': api_time
                }
            
            extracted_text = result['choices'][0]['message']['content'].strip()
            
            # Check for usage information
            usage_info = result.get('usage', {})
            
            print("✅ OCR analysis completed successfully!")
            print(f"📊 Tokens used: {usage_info.get('total_tokens', 'N/A')}")
            
            return {
                'success': True,
                'extracted_text': extracted_text,
                'api_time': api_time,
                'usage': usage_info,
                'confidence': 'High' if len(extracted_text) > 10 else 'Medium' if extracted_text != 'No text detected in the image.' else 'N/A'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f"OCR analysis failed: {str(e)}",
                'api_time': 0
            }

    def _run(self, image_path_url: str, thumbnail_url: Optional[str] = None) -> str:
        """Execute OCR analysis with comprehensive error handling and rich output."""
        
        print("🔍 Advanced OCR Tool - Starting Image Text Extraction")
        print("=" * 60)
        
        total_start_time = time.time()
        
        # Try primary image URL first
        print("🎯 Phase 1: Primary Image Download")
        image_result = self._download_and_encode_image(image_path_url, "primary")
        
        # If primary fails and thumbnail is available, try thumbnail
        if not image_result['success'] and thumbnail_url:
            print("\n⚠️  Primary image download failed, trying thumbnail...")
            print("🎯 Phase 2: Thumbnail Image Download")
            image_result = self._download_and_encode_image(thumbnail_url, "thumbnail")
        
        # If both failed, return error
        if not image_result['success']:
            total_time = time.time() - total_start_time
            
            error_response = {
                'extracted_text': '',
                'processing_status': 'FAILED',
                'error_details': {
                    'primary_url_error': image_result.get('error', 'Unknown error'),
                    'thumbnail_available': thumbnail_url is not None,
                    'total_processing_time': total_time,
                    'troubleshooting': [
                        "Verify the image URLs are accessible",
                        "Check if the images are in supported formats (JPG, PNG, GIF, BMP, TIFF, WEBP, JP2)",
                        "Ensure images are publicly accessible (not behind authentication)",
                        "Try accessing the URLs directly in a browser"
                    ]
                },
                'image_info': {
                    'primary_url': image_path_url,
                    'thumbnail_url': thumbnail_url,
                    'final_url_used': None,
                    'download_successful': False
                }
            }
            
            print(f"\n❌ OCR processing failed after {total_time:.2f} seconds")
            return json.dumps(error_response, indent=2)
        
        print(f"\n🎯 Phase 3: OCR Text Extraction")
        
        # Perform OCR analysis
        ocr_result = self._perform_ocr_analysis(
            image_result['base64_image'],
            image_result['content_type']
        )
        
        total_time = time.time() - total_start_time
        
        # Prepare final response
        if ocr_result['success']:
            print(f"\n🎉 OCR processing completed successfully in {total_time:.2f} seconds!")
            
            response = {
                'extracted_text': ocr_result['extracted_text'],
                'processing_status': 'SUCCESS',
                'confidence_level': ocr_result.get('confidence', 'High'),
                'image_info': {
                    'primary_url': image_path_url,
                    'thumbnail_url': thumbnail_url,
                    'final_url_used': image_result['url'],
                    'content_type': image_result['content_type'],
                    'file_size_bytes': image_result['file_size'],
                    'file_size_mb': round(image_result['file_size'] / 1024 / 1024, 2),
                    'download_time': image_result.get('download_time', 0),
                    'encoding_time': image_result.get('encode_time', 0),
                    'api_processing_time': ocr_result.get('api_time', 0),
                    'total_processing_time': total_time
                },
                'api_usage': ocr_result.get('usage', {}),
                'error_details': None
            }
        else:
            print(f"\n❌ OCR analysis failed after {total_time:.2f} seconds")
            
            response = {
                'extracted_text': '',
                'processing_status': 'FAILED',
                'error_details': {
                    'ocr_error': ocr_result.get('error', 'Unknown OCR error'),
                    'total_processing_time': total_time,
                    'troubleshooting': [
                        "Verify your OpenAI API key is valid and has sufficient credits",
                        "Check if the image contains readable text",
                        "Ensure the image quality is sufficient for OCR",
                        "Try with a different image format or resolution"
                    ]
                },
                'image_info': {
                    'primary_url': image_path_url,
                    'thumbnail_url': thumbnail_url,
                    'final_url_used': image_result['url'],
                    'download_successful': True,
                    'content_type': image_result['content_type'],
                    'file_size_bytes': image_result['file_size'],
                    'total_processing_time': total_time
                }
            }
        
        print("=" * 60)
        return json.dumps(response, indent=2)