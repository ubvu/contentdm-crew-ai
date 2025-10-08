from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Dict, Any, List
import requests
import json
import re
from urllib.parse import quote

class NamedEntityRecognitionInput(BaseModel):
    """Input schema for Named Entity Recognition Tool."""
    text: str = Field(..., description="The text to analyze for named entities")
    max_entities: int = Field(default=10, description="Maximum number of entities to extract and process")

class NamedEntityRecognitionTool(BaseTool):
    """Tool for extracting named entities from text and reconciling them with Wikipedia and DBpedia."""

    name: str = "named_entity_recognition_tool"
    description: str = (
        "Extracts named entities from text descriptions and reconciles them with Wikipedia and DBpedia. "
        "Returns structured data including entity text, type, Wikipedia URL, DBpedia URI, and confidence scores."
    )
    args_schema: Type[BaseModel] = NamedEntityRecognitionInput

    def _run(self, text: str, max_entities: int = 10) -> str:
        """
        Extract named entities from text and reconcile with Wikipedia and DBpedia.
        
        Args:
            text: Input text to analyze
            max_entities: Maximum number of entities to process
            
        Returns:
            JSON string with entity information
        """
        try:
            # Step 1: Extract potential entities using pattern matching
            potential_entities = self._extract_potential_entities(text)
            
            # Step 2: Limit to max_entities
            potential_entities = potential_entities[:max_entities]
            
            # Step 3: Reconcile with Wikipedia and DBpedia
            reconciled_entities = []
            
            for entity_text in potential_entities:
                entity_data = self._reconcile_entity(entity_text)
                if entity_data:
                    reconciled_entities.append(entity_data)
            
            result = {
                "input_text": text,
                "entities_found": len(reconciled_entities),
                "entities": reconciled_entities
            }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            return json.dumps({
                "error": f"Error processing text: {str(e)}",
                "entities_found": 0,
                "entities": []
            })
    
    def _extract_potential_entities(self, text: str) -> List[str]:
        """
        Extract potential named entities using pattern matching.
        This is a simple approach focusing on capitalized words and phrases.
        """
        # Pattern for potential entities (capitalized words/phrases)
        patterns = [
            r'\b[A-Z][a-z]+ [A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',  # Multi-word capitalized phrases
            r'\b[A-Z][a-z]{2,}\b',  # Single capitalized words (min 3 chars)
            r'\b[A-Z]{2,}\b'  # Acronyms
        ]
        
        entities = set()
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            entities.update(matches)
        
        # Filter out common words that shouldn't be entities
        common_words = {
            'The', 'This', 'That', 'These', 'Those', 'When', 'Where', 'What', 
            'Who', 'Why', 'How', 'And', 'But', 'Or', 'So', 'Then', 'Now',
            'Here', 'There', 'Today', 'Yesterday', 'Tomorrow'
        }
        
        filtered_entities = [e for e in entities if e not in common_words and len(e) > 2]
        
        return list(filtered_entities)
    
    def _reconcile_entity(self, entity_text: str) -> Dict[str, Any]:
        """
        Reconcile an entity with Wikipedia and DBpedia.
        
        Args:
            entity_text: The entity text to reconcile
            
        Returns:
            Dictionary with entity information
        """
        entity_data = {
            "entity_text": entity_text,
            "entity_type": "UNKNOWN",
            "wikipedia_url": None,
            "dbpedia_uri": None,
            "confidence_score": 0.0,
            "description": None
        }
        
        try:
            # Search Wikipedia
            wikipedia_data = self._search_wikipedia(entity_text)
            
            if wikipedia_data:
                entity_data.update(wikipedia_data)
                
                # Try to get DBpedia information
                dbpedia_data = self._search_dbpedia(entity_text)
                if dbpedia_data:
                    entity_data.update(dbpedia_data)
            
            return entity_data
            
        except Exception as e:
            entity_data["error"] = str(e)
            return entity_data
    
    def _search_wikipedia(self, entity_text: str) -> Dict[str, Any]:
        """
        Search Wikipedia for entity information.
        
        Args:
            entity_text: Entity text to search
            
        Returns:
            Dictionary with Wikipedia data
        """
        try:
            # Wikipedia search API
            search_url = "https://en.wikipedia.org/api/rest_v1/page/summary/"
            encoded_entity = quote(entity_text.replace(' ', '_'))
            
            response = requests.get(f"{search_url}{encoded_entity}", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                
                # Determine entity type based on categories or content
                entity_type = self._determine_entity_type(data.get('extract', ''))
                
                return {
                    "entity_type": entity_type,
                    "wikipedia_url": data.get('content_urls', {}).get('desktop', {}).get('page'),
                    "confidence_score": 0.8,  # High confidence for exact Wikipedia matches
                    "description": data.get('extract', '')
                }
            
            # If direct search fails, try Wikipedia search API
            return self._wikipedia_search_api(entity_text)
            
        except Exception as e:
            return {"error": f"Wikipedia search error: {str(e)}"}
    
    def _wikipedia_search_api(self, entity_text: str) -> Dict[str, Any]:
        """
        Use Wikipedia search API as fallback.
        """
        try:
            search_params = {
                'action': 'query',
                'format': 'json',
                'list': 'search',
                'srsearch': entity_text,
                'srlimit': 1
            }
            
            response = requests.get('https://en.wikipedia.org/api.php', 
                                  params=search_params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                search_results = data.get('query', {}).get('search', [])
                
                if search_results:
                    page_title = search_results[0]['title']
                    return {
                        "entity_type": self._determine_entity_type(search_results[0].get('snippet', '')),
                        "wikipedia_url": f"https://en.wikipedia.org/wiki/{quote(page_title.replace(' ', '_'))}",
                        "confidence_score": 0.6,  # Medium confidence for search matches
                        "description": search_results[0].get('snippet', '').replace('<span class="searchmatch">', '').replace('</span>', '')
                    }
            
            return {}
            
        except Exception:
            return {}
    
    def _search_dbpedia(self, entity_text: str) -> Dict[str, Any]:
        """
        Search DBpedia for additional entity information.
        
        Args:
            entity_text: Entity text to search
            
        Returns:
            Dictionary with DBpedia data
        """
        try:
            # DBpedia Lookup service
            lookup_url = "https://lookup.dbpedia.org/api/search"
            params = {
                'query': entity_text,
                'format': 'json',
                'maxResults': 1
            }
            
            response = requests.get(lookup_url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                results = data.get('results', [])
                
                if results:
                    result = results[0]
                    return {
                        "dbpedia_uri": result.get('uri'),
                        "entity_type": self._map_dbpedia_classes(result.get('classes', [])),
                        "confidence_score": max(0.7, float(result.get('refCount', 0)) / 100.0)
                    }
            
            return {}
            
        except Exception:
            return {}
    
    def _determine_entity_type(self, text: str) -> str:
        """
        Determine entity type based on text content.
        """
        text_lower = text.lower()
        
        # Person indicators
        person_indicators = ['born', 'died', 'actor', 'actress', 'singer', 'writer', 'politician', 'president', 'minister']
        if any(indicator in text_lower for indicator in person_indicators):
            return "PERSON"
        
        # Place indicators
        place_indicators = ['city', 'country', 'state', 'province', 'region', 'located', 'capital']
        if any(indicator in text_lower for indicator in place_indicators):
            return "PLACE"
        
        # Organization indicators
        org_indicators = ['company', 'corporation', 'organization', 'university', 'college', 'founded']
        if any(indicator in text_lower for indicator in org_indicators):
            return "ORGANIZATION"
        
        return "UNKNOWN"
    
    def _map_dbpedia_classes(self, classes: List[Dict]) -> str:
        """
        Map DBpedia classes to standard entity types.
        """
        if not classes:
            return "UNKNOWN"
        
        for cls in classes:
            uri = cls.get('uri', '').lower()
            if 'person' in uri:
                return "PERSON"
            elif any(term in uri for term in ['place', 'location', 'city', 'country']):
                return "PLACE"
            elif any(term in uri for term in ['organization', 'company', 'institution']):
                return "ORGANIZATION"
        
        return "UNKNOWN"