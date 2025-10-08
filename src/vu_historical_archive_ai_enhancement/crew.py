import os
import json
from crewai import LLM
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from vu_historical_archive_ai_enhancement.tools.named_entity_recognition_tool import NamedEntityRecognitionTool
from vu_historical_archive_ai_enhancement.tools.data_formatter_tool import DataFormatterTool
from vu_historical_archive_ai_enhancement.tools.contentdm_web_scraper import ContentDMWebScraperTool
from vu_historical_archive_ai_enhancement.tools.contentdm_api_tool import ContentDMApiTool
from vu_historical_archive_ai_enhancement.tools.workflow_status_checker import WorkflowStatusChecker
from vu_historical_archive_ai_enhancement.tools.vision_analysis_tool import VisionAnalysisTool
from vu_historical_archive_ai_enhancement.tools.advanced_ocr_tool import AdvancedOcrTool


from pydantic import BaseModel
from jambo import SchemaConverter

@CrewBase
class VuHistoricalArchiveAiEnhancementCrew:
    """VuHistoricalArchiveAiEnhancement crew"""

    
    @agent
    def contentdm_api_data_fetcher(self) -> Agent:

        
        return Agent(
            config=self.agents_config["contentdm_api_data_fetcher"],
            
            
            tools=[
				ContentDMApiTool()
            ],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            max_execution_time=None,
            llm=LLM(
                model="gpt-4o-mini",
                temperature=0.7,
            ),
            response_format=self._load_response_format("contentdm_api_data_fetcher"),
        )
    
    @agent
    def ai_vision_image_analyst(self) -> Agent:

        
        return Agent(
            config=self.agents_config["ai_vision_image_analyst"],
            
            
            tools=[
				VisionAnalysisTool()
            ],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            max_execution_time=None,
            llm=LLM(
                model="gpt-4o-mini",
                temperature=0.7,
            ),
            
        )
    
    @agent
    def ocr_text_extraction_specialist(self) -> Agent:

        
        return Agent(
            config=self.agents_config["ocr_text_extraction_specialist"],
            
            
            tools=[
				AdvancedOcrTool()
            ],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            max_execution_time=None,
            llm=LLM(
                model="gpt-4o-mini",
                temperature=0.7,
            ),
            
        )
    
    @agent
    def historical_description_writer(self) -> Agent:

        
        return Agent(
            config=self.agents_config["historical_description_writer"],
            
            
            tools=[
				WorkflowStatusChecker(),
				VisionAnalysisTool()
            ],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            max_execution_time=None,
            llm=LLM(
                model="gpt-4o-mini",
                temperature=0.7,
            ),
            
        )
    
    @agent
    def named_entity_recognition_specialist(self) -> Agent:

        
        return Agent(
            config=self.agents_config["named_entity_recognition_specialist"],
            
            
            tools=[
				NamedEntityRecognitionTool()
            ],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            max_execution_time=None,
            llm=LLM(
                model="gpt-4o-mini",
                temperature=0.7,
            ),
            
        )
    
    @agent
    def archive_data_compiler(self) -> Agent:

        
        return Agent(
            config=self.agents_config["archive_data_compiler"],
            
            
            tools=[
				DataFormatterTool()
            ],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            max_execution_time=None,
            llm=LLM(
                model="gpt-4o-mini",
                temperature=0.7,
            ),
            
        )
    
    @agent
    def web_metadata_scraper(self) -> Agent:

        
        return Agent(
            config=self.agents_config["web_metadata_scraper"],
            
            
            tools=[
				ContentDMWebScraperTool()
            ],
            reasoning=False,
            max_reasoning_attempts=None,
            inject_date=True,
            allow_delegation=False,
            max_iter=25,
            max_rpm=None,
            max_execution_time=None,
            llm=LLM(
                model="gpt-4o-mini",
                temperature=0.7,
            ),
            
        )
    

    
    @task
    def fetch_archive_data(self) -> Task:
        return Task(
            config=self.tasks_config["fetch_archive_data"],
            markdown=False,
            
            
        )
    
    @task
    def analyze_historical_images(self) -> Task:
        return Task(
            config=self.tasks_config["analyze_historical_images"],
            markdown=False,
            
            
        )
    
    @task
    def extract_text_content(self) -> Task:
        return Task(
            config=self.tasks_config["extract_text_content"],
            markdown=False,
            
            
        )
    
    @task
    def scrape_web_metadata(self) -> Task:
        return Task(
            config=self.tasks_config["scrape_web_metadata"],
            markdown=False,
            
            
        )
    
    @task
    def create_comprehensive_descriptions(self) -> Task:
        return Task(
            config=self.tasks_config["create_comprehensive_descriptions"],
            markdown=False,
            
            
        )
    
    @task
    def identify_named_entities(self) -> Task:
        return Task(
            config=self.tasks_config["identify_named_entities"],
            markdown=False,
            
            
        )
    
    @task
    def compile_excel_data_package(self) -> Task:
        return Task(
            config=self.tasks_config["compile_excel_data_package"],
            markdown=False,
            
            
        )
    

    @crew
    def crew(self) -> Crew:
        """Creates the VuHistoricalArchiveAiEnhancement crew"""
        return Crew(
            agents=self.agents,  # Automatically created by the @agent decorator
            tasks=self.tasks,  # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
        )

    def _load_response_format(self, name):
        with open(os.path.join(self.base_directory, "config", f"{name}.json")) as f:
            json_schema = json.loads(f.read())

        return SchemaConverter.build(json_schema)
