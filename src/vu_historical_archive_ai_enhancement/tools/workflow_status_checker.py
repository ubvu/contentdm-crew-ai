from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Dict, Any, List
import json
import re

class WorkflowStatusInput(BaseModel):
    """Input schema for Workflow Status Checker Tool."""
    processed_data: str = Field(
        ..., 
        description="The processed data from previous workflow steps (JSON string or text)"
    )
    workflow_step: str = Field(
        default="general",
        description="The current workflow step being analyzed (e.g., 'vision_analysis', 'ocr_processing')"
    )
    critical_threshold: int = Field(
        default=1,
        description="Number of critical failures that trigger CRITICAL_STOP (default: 1)"
    )

class WorkflowStatusChecker(BaseTool):
    """Tool for checking workflow status and detecting critical failure indicators."""

    name: str = "workflow_status_checker"
    description: str = (
        "Analyzes processed data from workflow steps to detect critical failure indicators "
        "like IMAGE_NOT_ACCESSIBLE messages, missing URLs, failed vision analysis, and "
        "failed OCR processing. Returns status recommendations (CONTINUE, CONTINUE_LIMITED, "
        "or CRITICAL_STOP) with failure summaries and next action suggestions."
    )
    args_schema: Type[BaseModel] = WorkflowStatusInput

    def _run(self, processed_data: str, workflow_step: str = "general", critical_threshold: int = 1) -> str:
        try:
            # Initialize analysis results
            failures = {
                "critical": [],
                "warnings": [],
                "info": []
            }
            
            # Parse data if it's JSON
            parsed_data = None
            try:
                parsed_data = json.loads(processed_data) if processed_data.strip().startswith('{') or processed_data.strip().startswith('[') else None
            except json.JSONDecodeError:
                # Not JSON, treat as plain text
                pass
            
            # Check for critical failure indicators
            self._check_image_accessibility(processed_data, failures)
            self._check_missing_urls(processed_data, parsed_data, failures)
            self._check_vision_analysis_failures(processed_data, failures)
            self._check_ocr_failures(processed_data, failures)
            self._check_general_error_patterns(processed_data, failures)
            
            # Additional checks for structured data
            if parsed_data:
                self._check_structured_data_issues(parsed_data, failures)
            
            # Determine status based on failures
            status = self._determine_status(failures, critical_threshold)
            
            # Generate summary and recommendations
            summary = self._generate_summary(failures, status, workflow_step)
            
            # Format final response
            response = {
                "status": status,
                "workflow_step": workflow_step,
                "critical_failures": len(failures["critical"]),
                "warnings": len(failures["warnings"]),
                "summary": summary,
                "failures_detected": {
                    "critical": failures["critical"],
                    "warnings": failures["warnings"],
                    "info": failures["info"]
                },
                "next_actions": self._suggest_next_actions(status, failures)
            }
            
            return json.dumps(response, indent=2)
            
        except Exception as e:
            return f"Error analyzing workflow status: {str(e)}"

    def _check_image_accessibility(self, data: str, failures: Dict[str, List]):
        """Check for IMAGE_NOT_ACCESSIBLE messages."""
        if "IMAGE_NOT_ACCESSIBLE" in data.upper():
            count = data.upper().count("IMAGE_NOT_ACCESSIBLE")
            failures["critical"].append(f"Found {count} IMAGE_NOT_ACCESSIBLE error(s)")

    def _check_missing_urls(self, data: str, parsed_data: Any, failures: Dict[str, List]):
        """Check for missing image URLs."""
        # Check for empty URL patterns
        url_patterns = [
            r'url["\s]*:["\s]*["\']\s*["\']',  # "url": ""
            r'image_url["\s]*:["\s]*["\']\s*["\']',  # "image_url": ""
            r'src["\s]*=["\s]*["\']\s*["\']'  # src=""
        ]
        
        for pattern in url_patterns:
            matches = re.findall(pattern, data, re.IGNORECASE)
            if matches:
                failures["warnings"].append(f"Found {len(matches)} empty URL field(s)")
        
        # Check structured data for missing URLs
        if parsed_data:
            missing_urls = self._find_missing_urls_in_structure(parsed_data)
            if missing_urls:
                failures["warnings"].extend(missing_urls)

    def _check_vision_analysis_failures(self, data: str, failures: Dict[str, List]):
        """Check for vision analysis failures."""
        vision_error_patterns = [
            r'vision.*failed',
            r'image.*analysis.*error',
            r'visual.*processing.*failed',
            r'cannot.*process.*image',
            r'vision.*api.*error'
        ]
        
        for pattern in vision_error_patterns:
            matches = re.findall(pattern, data, re.IGNORECASE)
            if matches:
                failures["critical"].append(f"Vision analysis failure detected: {len(matches)} instance(s)")
                break

    def _check_ocr_failures(self, data: str, failures: Dict[str, List]):
        """Check for OCR processing failures."""
        ocr_error_patterns = [
            r'ocr.*failed',
            r'text.*extraction.*error',
            r'ocr.*processing.*failed',
            r'cannot.*extract.*text',
            r'ocr.*api.*error'
        ]
        
        for pattern in ocr_error_patterns:
            matches = re.findall(pattern, data, re.IGNORECASE)
            if matches:
                failures["critical"].append(f"OCR processing failure detected: {len(matches)} instance(s)")
                break

    def _check_general_error_patterns(self, data: str, failures: Dict[str, List]):
        """Check for general error patterns."""
        error_patterns = {
            "critical": [
                r'fatal.*error',
                r'critical.*failure',
                r'system.*crash',
                r'unable.*to.*proceed'
            ],
            "warnings": [
                r'warning:',
                r'deprecated',
                r'partial.*failure',
                r'timeout.*occurred'
            ]
        }
        
        for severity, patterns in error_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, data, re.IGNORECASE)
                if matches:
                    failures[severity].append(f"General {severity} pattern detected: {len(matches)} instance(s)")

    def _check_structured_data_issues(self, data: Any, failures: Dict[str, List]):
        """Check structured data for common issues."""
        if isinstance(data, dict):
            # Check for error fields
            if data.get('error') or data.get('errors'):
                failures["critical"].append("Error field found in structured data")
            
            # Check for status fields indicating failure
            status = data.get('status', '').lower()
            if status in ['failed', 'error', 'critical']:
                failures["critical"].append(f"Failure status detected: {status}")
            elif status in ['warning', 'partial']:
                failures["warnings"].append(f"Warning status detected: {status}")
            
            # Check for empty required fields
            required_fields = ['data', 'result', 'output', 'content']
            for field in required_fields:
                if field in data and not data[field]:
                    failures["warnings"].append(f"Required field '{field}' is empty")

    def _find_missing_urls_in_structure(self, data: Any, path: str = "") -> List[str]:
        """Recursively find missing URLs in structured data."""
        missing = []
        
        if isinstance(data, dict):
            for key, value in data.items():
                new_path = f"{path}.{key}" if path else key
                if 'url' in key.lower() and (not value or value in ['', None]):
                    missing.append(f"Missing URL at path: {new_path}")
                elif isinstance(value, (dict, list)):
                    missing.extend(self._find_missing_urls_in_structure(value, new_path))
        
        elif isinstance(data, list):
            for i, item in enumerate(data):
                new_path = f"{path}[{i}]" if path else f"[{i}]"
                missing.extend(self._find_missing_urls_in_structure(item, new_path))
        
        return missing

    def _determine_status(self, failures: Dict[str, List], critical_threshold: int) -> str:
        """Determine the workflow status based on failures."""
        critical_count = len(failures["critical"])
        warning_count = len(failures["warnings"])
        
        if critical_count >= critical_threshold:
            return "CRITICAL_STOP"
        elif critical_count > 0 or warning_count > 2:
            return "CONTINUE_LIMITED"
        else:
            return "CONTINUE"

    def _generate_summary(self, failures: Dict[str, List], status: str, workflow_step: str) -> str:
        """Generate a summary of the analysis."""
        critical_count = len(failures["critical"])
        warning_count = len(failures["warnings"])
        
        summary_parts = [f"Workflow step '{workflow_step}' analysis complete."]
        
        if status == "CRITICAL_STOP":
            summary_parts.append(f"CRITICAL ISSUES DETECTED: {critical_count} critical failure(s) found.")
        elif status == "CONTINUE_LIMITED":
            summary_parts.append(f"PARTIAL ISSUES: {critical_count} critical and {warning_count} warning(s) detected.")
        else:
            summary_parts.append("All systems operating normally.")
        
        if failures["critical"]:
            summary_parts.append("Critical failures: " + "; ".join(failures["critical"]))
        
        if failures["warnings"]:
            summary_parts.append("Warnings: " + "; ".join(failures["warnings"][:3]))  # Limit to first 3
        
        return " ".join(summary_parts)

    def _suggest_next_actions(self, status: str, failures: Dict[str, List]) -> List[str]:
        """Suggest next actions based on status and failures."""
        actions = []
        
        if status == "CRITICAL_STOP":
            actions.extend([
                "Stop workflow execution immediately",
                "Review and fix critical failures before proceeding",
                "Check system logs for detailed error information",
                "Verify all required resources (images, APIs) are accessible",
                "Contact system administrator if issues persist"
            ])
        
        elif status == "CONTINUE_LIMITED":
            actions.extend([
                "Proceed with caution - some features may be limited",
                "Monitor subsequent steps closely for cascading failures",
                "Consider alternative processing methods for failed components",
                "Document partial failures for future reference"
            ])
        
        else:
            actions.extend([
                "Continue with normal workflow execution",
                "Monitor for any emerging issues in subsequent steps"
            ])
        
        # Add specific actions based on failure types
        if any("IMAGE_NOT_ACCESSIBLE" in f for f in failures["critical"]):
            actions.append("Verify image URLs and network connectivity")
        
        if any("vision" in f.lower() for f in failures["critical"]):
            actions.append("Check vision API service status and credentials")
        
        if any("ocr" in f.lower() for f in failures["critical"]):
            actions.append("Verify OCR service availability and input image quality")
        
        return actions