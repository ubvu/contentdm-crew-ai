from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Dict, Any, Optional
import requests
from bs4 import BeautifulSoup
import json
import re

class ContentDMScraperInput(BaseModel):
    """Input schema for ContentDM Web Scraper Tool."""
    collection: str = Field(..., description="The ContentDM collection identifier")
    record_id: str = Field(..., description="The record ID within the collection")

class ContentDMWebScraperTool(BaseTool):
    """Tool for scraping ContentDM web pages to extract structured metadata."""

    name: str = "ContentDM Web Scraper"
    description: str = (
        "Scrapes ContentDM web pages to extract structured metadata from compound object descriptions "
        "and general page information. Takes collection and record_id as parameters to construct URLs "
        "and extract metadata including title, description, date, creator, subject, and other fields."
    )
    args_schema: Type[BaseModel] = ContentDMScraperInput

    def _run(self, collection: str, record_id: str) -> str:
        try:
            # Construct the ContentDM URL
            url = f"https://vu.contentdm.oclc.org/digital/collection/{collection}/id/{record_id}"
            
            # Set headers to mimic a real browser request
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            # Make the HTTP request
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            # Parse the HTML content
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Initialize result dictionary
            result = {
                "url": url,
                "status": "success",
                "general_metadata": {},
                "compound_object_metadata": {},
                "all_metadata_fields": {}
            }
            
            # Extract general page metadata
            self._extract_general_metadata(soup, result)
            
            # Extract compound object description metadata
            self._extract_compound_object_metadata(soup, result)
            
            # Extract all visible metadata from the page
            self._extract_all_metadata_fields(soup, result)
            
            return json.dumps(result, indent=2, ensure_ascii=False)
            
        except requests.exceptions.RequestException as e:
            return json.dumps({
                "url": f"https://vu.contentdm.oclc.org/digital/collection/{collection}/id/{record_id}",
                "status": "error",
                "error_type": "request_error",
                "error_message": str(e)
            }, indent=2)
            
        except Exception as e:
            return json.dumps({
                "url": f"https://vu.contentdm.oclc.org/digital/collection/{collection}/id/{record_id}",
                "status": "error",
                "error_type": "parsing_error",
                "error_message": str(e)
            }, indent=2)

    def _extract_general_metadata(self, soup: BeautifulSoup, result: Dict[str, Any]) -> None:
        """Extract general page metadata like title and meta tags."""
        try:
            # Extract page title
            title_tag = soup.find('title')
            if title_tag:
                result["general_metadata"]["page_title"] = title_tag.get_text().strip()
            
            # Extract meta description
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc:
                result["general_metadata"]["meta_description"] = meta_desc.get('content', '').strip()
            
            # Extract meta keywords
            meta_keywords = soup.find('meta', attrs={'name': 'keywords'})
            if meta_keywords:
                result["general_metadata"]["meta_keywords"] = meta_keywords.get('content', '').strip()
                
        except Exception as e:
            result["general_metadata"]["extraction_error"] = str(e)

    def _extract_compound_object_metadata(self, soup: BeautifulSoup, result: Dict[str, Any]) -> None:
        """Extract metadata specifically from the compound object description section."""
        try:
            # Look for the specific div with id "compoundObjectDescription"
            compound_div = soup.find('div', id='compoundObjectDescription')
            
            if compound_div:
                result["compound_object_metadata"]["found"] = True
                result["compound_object_metadata"]["content"] = {}
                
                # Extract all text content
                all_text = compound_div.get_text().strip()
                if all_text:
                    result["compound_object_metadata"]["full_text"] = all_text
                
                # Look for structured data within the div
                self._parse_structured_metadata(compound_div, result["compound_object_metadata"]["content"])
                
            else:
                result["compound_object_metadata"]["found"] = False
                result["compound_object_metadata"]["message"] = "No div with id 'compoundObjectDescription' found"
                
        except Exception as e:
            result["compound_object_metadata"]["extraction_error"] = str(e)

    def _extract_all_metadata_fields(self, soup: BeautifulSoup, result: Dict[str, Any]) -> None:
        """Extract all visible metadata fields from various sections of the page."""
        try:
            metadata_fields = {}
            
            # Look for common metadata patterns
            # Pattern 1: dt/dd pairs (definition lists)
            dt_dd_pairs = soup.find_all(['dt', 'dd'])
            current_key = None
            
            for element in dt_dd_pairs:
                if element.name == 'dt':
                    current_key = element.get_text().strip().rstrip(':')
                elif element.name == 'dd' and current_key:
                    value = element.get_text().strip()
                    if value:
                        metadata_fields[current_key] = value
                    current_key = None
            
            # Pattern 2: Look for divs or spans with class containing "metadata", "field", or "info"
            metadata_containers = soup.find_all(['div', 'span', 'p'], 
                                              class_=re.compile(r'(metadata|field|info|detail|description)', re.I))
            
            for container in metadata_containers:
                text = container.get_text().strip()
                if ':' in text and len(text) < 500:  # Avoid very long text blocks
                    parts = text.split(':', 1)
                    if len(parts) == 2:
                        key = parts[0].strip()
                        value = parts[1].strip()
                        if key and value:
                            metadata_fields[key] = value
            
            # Pattern 3: Look for specific ContentDM metadata sections
            self._extract_contentdm_specific_fields(soup, metadata_fields)
            
            result["all_metadata_fields"] = metadata_fields
            
        except Exception as e:
            result["all_metadata_fields"]["extraction_error"] = str(e)

    def _parse_structured_metadata(self, container, result_dict: Dict[str, Any]) -> None:
        """Parse structured metadata from a container element."""
        try:
            # Look for label-value pairs
            labels = container.find_all(['label', 'span', 'div'], 
                                      class_=re.compile(r'(label|field|metadata)', re.I))
            
            for label in labels:
                label_text = label.get_text().strip().rstrip(':')
                if label_text:
                    # Look for the corresponding value
                    next_sibling = label.find_next_sibling()
                    if next_sibling:
                        value = next_sibling.get_text().strip()
                        if value:
                            result_dict[label_text] = value
                            
        except Exception:
            pass  # Silently continue if this specific parsing fails

    def _extract_contentdm_specific_fields(self, soup: BeautifulSoup, metadata_fields: Dict[str, str]) -> None:
        """Extract ContentDM-specific metadata fields."""
        try:
            # Common ContentDM field patterns
            contentdm_patterns = [
                'title', 'creator', 'subject', 'description', 'date', 
                'type', 'format', 'identifier', 'source', 'language',
                'relation', 'coverage', 'rights'
            ]
            
            for pattern in contentdm_patterns:
                # Look for elements with IDs or classes matching the pattern
                elements = soup.find_all(['div', 'span', 'p', 'td'], 
                                       attrs={'class': re.compile(pattern, re.I)})
                elements.extend(soup.find_all(['div', 'span', 'p', 'td'], 
                                            attrs={'id': re.compile(pattern, re.I)}))
                
                for element in elements:
                    text = element.get_text().strip()
                    if text and len(text) < 1000:  # Reasonable length limit
                        key = pattern.title()
                        if key not in metadata_fields or len(text) > len(metadata_fields[key]):
                            metadata_fields[key] = text
                            
        except Exception:
            pass  # Silently continue if this specific parsing fails