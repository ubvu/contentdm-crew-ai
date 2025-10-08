from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Dict, Any, List, Union
import csv
import io
import json

class DataFormatterInput(BaseModel):
    """Input schema for Data Formatter Tool."""
    archive_data: Union[List[Dict[str, Any]], Dict[str, Any]] = Field(
        ..., 
        description="Structured historical archive data to format. Can be a single record or list of records"
    )
    include_metadata_sheet: bool = Field(
        default=True, 
        description="Whether to create a separate sheet for detailed metadata"
    )
    include_entities_sheet: bool = Field(
        default=True, 
        description="Whether to create a separate sheet for named entities"
    )
    flatten_nested: bool = Field(
        default=True, 
        description="Whether to flatten nested JSON structures into dot notation"
    )

class DataFormatterTool(BaseTool):
    """Tool for formatting historical archive data into CSV-compatible strings for Excel import."""

    name: str = "Data Formatter Tool"
    description: str = (
        "Formats structured historical archive data into CSV-compatible string format. "
        "Handles nested data structures, escapes special characters properly, and can create "
        "multiple output sheets for different data aspects. Works entirely in memory without "
        "file system operations."
    )
    args_schema: Type[BaseModel] = DataFormatterInput

    def _flatten_dict(self, d: Dict[str, Any], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
        """Flatten nested dictionary structures."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                # Handle list of dictionaries by creating indexed keys
                for i, item in enumerate(v):
                    if isinstance(item, dict):
                        items.extend(self._flatten_dict(item, f"{new_key}[{i}]", sep=sep).items())
                    else:
                        items.append((f"{new_key}[{i}]", str(item)))
            elif isinstance(v, list):
                # Handle simple lists by joining with semicolons
                items.append((new_key, '; '.join(str(item) for item in v)))
            else:
                items.append((new_key, v))
        return dict(items)

    def _safe_string(self, value: Any) -> str:
        """Convert any value to a safe string for CSV."""
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    def _create_csv_string(self, data: List[Dict[str, Any]], sheet_name: str) -> str:
        """Create CSV string from list of dictionaries."""
        if not data:
            return f"# {sheet_name} - No data available\n"
        
        # Get all unique keys across all records
        all_keys = set()
        for record in data:
            all_keys.update(record.keys())
        
        fieldnames = sorted(list(all_keys))
        
        # Create CSV in memory
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        
        # Write header
        writer.writeheader()
        
        # Write data rows
        for record in data:
            # Convert all values to safe strings
            safe_record = {k: self._safe_string(v) for k, v in record.items()}
            writer.writerow(safe_record)
        
        csv_content = output.getvalue()
        output.close()
        
        return csv_content

    def _extract_main_records(self, archive_data: List[Dict[str, Any]], flatten: bool) -> List[Dict[str, Any]]:
        """Extract main record information."""
        main_records = []
        
        for record in archive_data:
            main_record = {}
            
            # Core identification fields
            main_record['collection_reference'] = record.get('collection_reference', '')
            main_record['record_id'] = record.get('record_id', '')
            main_record['title'] = record.get('title', '')
            main_record['date'] = record.get('date', '')
            main_record['description'] = record.get('description', '')
            
            # AI Vision description
            main_record['ai_vision_description'] = record.get('ai_vision_description', '')
            
            # OCR text (truncated for main view)
            ocr_text = record.get('ocr_text', '')
            if len(ocr_text) > 200:
                main_record['ocr_text_preview'] = ocr_text[:200] + '...'
            else:
                main_record['ocr_text_preview'] = ocr_text
            
            # Final comprehensive description
            main_record['final_description'] = record.get('final_description', '')
            
            # Count of named entities
            entities = record.get('named_entities', [])
            main_record['entity_count'] = len(entities) if isinstance(entities, list) else 0
            
            if flatten:
                # Flatten any remaining nested structures
                flattened = self._flatten_dict(record)
                for key, value in flattened.items():
                    if key not in main_record:
                        main_record[key] = value
            else:
                # Include other top-level fields
                for key, value in record.items():
                    if key not in main_record:
                        main_record[key] = value
            
            main_records.append(main_record)
        
        return main_records

    def _extract_metadata_records(self, archive_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract detailed metadata for each record."""
        metadata_records = []
        
        for record in archive_data:
            metadata_record = {
                'record_id': record.get('record_id', ''),
                'collection_reference': record.get('collection_reference', ''),
            }
            
            # Include original metadata fields
            metadata = record.get('metadata', {})
            if isinstance(metadata, dict):
                for key, value in metadata.items():
                    metadata_record[f'metadata_{key}'] = self._safe_string(value)
            
            # Include full OCR text
            metadata_record['full_ocr_text'] = record.get('ocr_text', '')
            
            # Technical details
            metadata_record['image_format'] = record.get('image_format', '')
            metadata_record['file_size'] = record.get('file_size', '')
            metadata_record['dimensions'] = record.get('dimensions', '')
            
            metadata_records.append(metadata_record)
        
        return metadata_records

    def _extract_entity_records(self, archive_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract named entities with their links."""
        entity_records = []
        
        for record in archive_data:
            record_id = record.get('record_id', '')
            entities = record.get('named_entities', [])
            
            if isinstance(entities, list):
                for entity in entities:
                    if isinstance(entity, dict):
                        entity_record = {
                            'record_id': record_id,
                            'entity_text': entity.get('text', ''),
                            'entity_type': entity.get('type', ''),
                            'wikipedia_link': entity.get('wikipedia_link', ''),
                            'dbpedia_link': entity.get('dbpedia_link', ''),
                            'confidence': entity.get('confidence', ''),
                        }
                        entity_records.append(entity_record)
        
        return entity_records

    def _run(self, archive_data: Union[List[Dict[str, Any]], Dict[str, Any]], 
             include_metadata_sheet: bool, include_entities_sheet: bool, 
             flatten_nested: bool) -> str:
        try:
            # Normalize input to list format
            if isinstance(archive_data, dict):
                data_list = [archive_data]
            else:
                data_list = archive_data
            
            if not data_list:
                return "Error: No archive data provided"
            
            results = {
                'sheets': {},
                'formatting_instructions': [],
                'summary': {
                    'total_records': len(data_list),
                    'sheets_created': []
                }
            }
            
            # Create main records sheet
            main_records = self._extract_main_records(data_list, flatten_nested)
            main_csv = self._create_csv_string(main_records, "Main Records")
            results['sheets']['main_records'] = main_csv
            results['summary']['sheets_created'].append('main_records')
            
            # Create metadata sheet if requested
            if include_metadata_sheet:
                metadata_records = self._extract_metadata_records(data_list)
                if metadata_records:
                    metadata_csv = self._create_csv_string(metadata_records, "Detailed Metadata")
                    results['sheets']['metadata'] = metadata_csv
                    results['summary']['sheets_created'].append('metadata')
            
            # Create entities sheet if requested
            if include_entities_sheet:
                entity_records = self._extract_entity_records(data_list)
                if entity_records:
                    entities_csv = self._create_csv_string(entity_records, "Named Entities")
                    results['sheets']['entities'] = entities_csv
                    results['summary']['sheets_created'].append('entities')
            
            # Add formatting instructions
            results['formatting_instructions'] = [
                "1. Each sheet can be imported separately into Excel",
                "2. Use 'Data > From Text/CSV' in Excel for best results",
                "3. Choose UTF-8 encoding when importing",
                "4. Links in entity sheet are clickable when imported as hyperlinks",
                "5. Long text fields may need column width adjustment",
                "6. Nested data has been flattened using dot notation (e.g., metadata.author)"
            ]
            
            return json.dumps(results, indent=2, ensure_ascii=False)
            
        except Exception as e:
            return f"Error formatting archive data: {str(e)}"