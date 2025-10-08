from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Dict, Any
import requests
import json
from requests.exceptions import RequestException, Timeout

class ContentDMApiInput(BaseModel):
    """Input schema for ContentDM API Tool."""
    collection: str = Field(
        ...,
        description="The collection identifier/alias in ContentDM"
    )
    record_id: str = Field(
        ...,
        description="The record ID of the item to retrieve"
    )

class ContentDMApiTool(BaseTool):
    """Tool for accessing ContentDM digital collections API with robust timeout and error handling."""

    name: str = "contentdm_api_tool"
    description: str = (
        "Retrieves comprehensive information from ContentDM digital collections with robust "
        "timeout management, image URL validation, and reliable fallback strategies. "
        "Always returns tested, working image URLs or clear failure indicators for downstream processing."
    )
    args_schema: Type[BaseModel] = ContentDMApiInput

    def _validate_image_url(self, url: str, timeout: int = 5) -> Dict[str, Any]:
        """
        Validate if an image URL is accessible and working.
        
        Args:
            url: The image URL to validate
            timeout: Timeout in seconds for the validation request
            
        Returns:
            Dict with validation results including accessibility and content type
        """
        validation_result = {
            "url": url,
            "accessible": False,
            "content_type": None,
            "error": None,
            "response_time": None
        }
        
        try:
            import time
            start_time = time.time()
            
            # Use HEAD request for faster validation
            response = requests.head(url, timeout=timeout, allow_redirects=True)
            
            validation_result["response_time"] = round(time.time() - start_time, 2)
            
            if response.status_code == 200:
                validation_result["accessible"] = True
                validation_result["content_type"] = response.headers.get('content-type', '')
            else:
                validation_result["error"] = f"HTTP {response.status_code}"
                
        except Timeout:
            validation_result["error"] = f"Timeout after {timeout} seconds"
        except RequestException as e:
            validation_result["error"] = f"Request failed: {str(e)}"
        except Exception as e:
            validation_result["error"] = f"Unexpected error: {str(e)}"
            
        return validation_result

    def _get_working_image_url(self, collection: str, record_id: str) -> Dict[str, Any]:
        """
        Get a working image URL with robust fallback strategy.
        
        Args:
            collection: ContentDM collection identifier
            record_id: Record ID of the item
            
        Returns:
            Dict with working URL and status information
        """
        result = {
            "working_image_url": None,
            "image_accessible": False,
            "url_type": None,  # "full_image" or "thumbnail"
            "validation_details": [],
            "fallback_attempted": False,
            "errors": []
        }
        
        # Define URLs to test
        full_image_url = f"https://vu.contentdm.oclc.org/utils/getfile/collection/{collection}/id/{record_id}/"
        thumbnail_url = f"https://vu.contentdm.oclc.org/utils/getthumbnail/collection/{collection}/id/{record_id}"
        
        # Step 1: Try full image with short timeout (5 seconds)
        try:
            full_validation = self._validate_image_url(full_image_url, timeout=5)
            result["validation_details"].append({
                "type": "full_image",
                "validation": full_validation
            })
            
            if full_validation["accessible"]:
                result["working_image_url"] = full_image_url
                result["image_accessible"] = True
                result["url_type"] = "full_image"
                return result
            else:
                result["errors"].append(f"Full image failed: {full_validation['error']}")
                
        except Exception as e:
            result["errors"].append(f"Full image validation error: {str(e)}")
        
        # Step 2: Fallback to thumbnail immediately
        result["fallback_attempted"] = True
        
        try:
            thumb_validation = self._validate_image_url(thumbnail_url, timeout=5)
            result["validation_details"].append({
                "type": "thumbnail",
                "validation": thumb_validation
            })
            
            if thumb_validation["accessible"]:
                result["working_image_url"] = thumbnail_url
                result["image_accessible"] = True
                result["url_type"] = "thumbnail"
                return result
            else:
                result["errors"].append(f"Thumbnail failed: {thumb_validation['error']}")
                
        except Exception as e:
            result["errors"].append(f"Thumbnail validation error: {str(e)}")
        
        # Step 3: No working URLs found
        result["errors"].append("No accessible image URLs found")
        return result

    def _run(self, collection: str, record_id: str) -> str:
        """
        Retrieve comprehensive information from ContentDM API with robust error handling.
        
        Args:
            collection: ContentDM collection identifier
            record_id: Record ID of the item
            
        Returns:
            JSON string with item metadata, validated image access, and status indicators
        """
        base_url = "https://vu.contentdm.oclc.org/digital/bl/dmwebservices/index.php"
        result = {
            "collection": collection,
            "record_id": record_id,
            "metadata": None,
            "image_info": None,
            "image_access": {
                "working_image_url": None,
                "image_accessible": False,
                "url_type": None,
                "full_image_url": None,
                "thumbnail_url": None,
                "validation_details": [],
                "fallback_attempted": False
            },
            "errors": [],
            "processing_time": None
        }

        try:
            import time
            start_time = time.time()
            
            # Step 1: Get item metadata with short timeout
            metadata_url = f"{base_url}?q=dmGetItemInfo/{collection}/{record_id}/json"
            
            try:
                metadata_response = requests.get(metadata_url, timeout=8)
                if metadata_response.status_code == 200:
                    try:
                        metadata_data = metadata_response.json()
                        result["metadata"] = metadata_data
                    except json.JSONDecodeError:
                        result["errors"].append("Invalid JSON response from metadata endpoint")
                elif metadata_response.status_code == 403:
                    result["errors"].append("Access forbidden (403) for metadata endpoint")
                elif metadata_response.status_code == 404:
                    result["errors"].append("Item not found (404) in collection")
                else:
                    result["errors"].append(f"Metadata request failed with status {metadata_response.status_code}")
            except Timeout:
                result["errors"].append("Metadata request timed out after 8 seconds")
            except RequestException as e:
                result["errors"].append(f"Metadata request failed: {str(e)}")

            # Step 2: Get image info with short timeout
            image_info_url = f"{base_url}?q=dmGetImageInfo/{collection}/{record_id}/json"
            
            try:
                image_info_response = requests.get(image_info_url, timeout=8)
                if image_info_response.status_code == 200:
                    try:
                        image_info_data = image_info_response.json()
                        result["image_info"] = image_info_data
                    except json.JSONDecodeError:
                        result["errors"].append("Invalid JSON response from image info endpoint")
                elif image_info_response.status_code == 403:
                    result["errors"].append("Access forbidden (403) for image info endpoint")
                elif image_info_response.status_code == 404:
                    result["errors"].append("Image info not found (404)")
                else:
                    result["errors"].append(f"Image info request failed with status {image_info_response.status_code}")
            except Timeout:
                result["errors"].append("Image info request timed out after 8 seconds")
            except RequestException as e:
                result["errors"].append(f"Image info request failed: {str(e)}")

            # Step 3: Get working image URL with robust validation and fallback
            image_access_result = self._get_working_image_url(collection, record_id)
            
            # Update result with image access information
            result["image_access"]["working_image_url"] = image_access_result["working_image_url"]
            result["image_access"]["image_accessible"] = image_access_result["image_accessible"]
            result["image_access"]["url_type"] = image_access_result["url_type"]
            result["image_access"]["validation_details"] = image_access_result["validation_details"]
            result["image_access"]["fallback_attempted"] = image_access_result["fallback_attempted"]
            
            # Set the full URLs for reference (even if not accessible)
            result["image_access"]["full_image_url"] = f"https://vu.contentdm.oclc.org/utils/getfile/collection/{collection}/id/{record_id}/"
            result["image_access"]["thumbnail_url"] = f"https://vu.contentdm.oclc.org/utils/getthumbnail/collection/{collection}/id/{record_id}"
            
            # Add any image access errors to main errors list
            result["errors"].extend(image_access_result["errors"])
            
            # Calculate processing time
            result["processing_time"] = round(time.time() - start_time, 2)

            # Provide comprehensive summary
            summary = {
                "collection": collection,
                "record_id": record_id,
                "metadata_available": result["metadata"] is not None,
                "image_info_available": result["image_info"] is not None,
                "image_accessible": result["image_access"]["image_accessible"],
                "working_image_url": result["image_access"]["working_image_url"],
                "image_type_available": result["image_access"]["url_type"],
                "fallback_used": result["image_access"]["fallback_attempted"],
                "error_count": len(result["errors"]),
                "processing_time_seconds": result["processing_time"],
                "status": "success" if result["image_access"]["image_accessible"] else "no_image_access"
            }
            
            result["summary"] = summary
            
            # Add clear status message
            if result["image_access"]["image_accessible"]:
                result["status_message"] = f"Successfully retrieved working {result['image_access']['url_type']} URL"
            else:
                result["status_message"] = "No accessible image URLs found. Both full image and thumbnail requests failed."

            return json.dumps(result, indent=2)

        except Exception as e:
            # Comprehensive error handling for unexpected issues
            error_result = {
                "collection": collection,
                "record_id": record_id,
                "error": f"Unexpected error occurred: {str(e)}",
                "metadata": None,
                "image_info": None,
                "image_access": {
                    "working_image_url": None,
                    "image_accessible": False,
                    "url_type": None,
                    "validation_details": [],
                    "fallback_attempted": False
                },
                "summary": {
                    "error_count": 1, 
                    "status": "critical_error",
                    "image_accessible": False,
                    "working_image_url": None
                },
                "status_message": f"Critical error prevented tool execution: {str(e)}"
            }
            return json.dumps(error_result, indent=2)