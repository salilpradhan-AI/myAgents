from crewai import Agent, Task, Crew, Process
from langchain_openai import OpenAI
from crewai_tools import SerperDevTool
import os
from dotenv import load_dotenv

search_tool = SerperDevTool()


os.environ["OPENAI_MODEL_NAME"]="gpt-4o-mini"
# os.environ["OPENAI_MODEL_NAME"]="gpt-3.5-turbo"

# data gatherer

datagatherer = Agent(
    role='Data Gatherer',
    goal='Find the latest and most relevant market data',
    backstory='You are an expert market researcher with a nack of finding relevant data regarding a product',
    tools=[search_tool]
)

datagatherer_task = Task(
    description='Gather recent market data about solar panel providers',
    agent=datagatherer,
    expected_output='Gather data about 5 most popular solar panel providers that offer service in the zip code 94539. Find an approximate quote for a 2000 square feet ranch style single family house. Summarize customer reviews for each of the providers.'
)

# data analyzer

dataanalyzer = Agent(
    role='Data Analyzer',
    goal='Analyze the data to suggest the best solar provider',
    backstory='You are an expert data analyst with a nack of analyzing data about a product on various product dimensions  such as price, quality, durability and other key attributes',
    tools=[search_tool]
)

dataanalyzer_task = Task(
    description='Analyze recent market data about solar panel providers',
    agent=dataanalyzer,
    expected_output='Analyze the data to come up with the suggestion for the best solar panel provider.'
)

# report generator

reportgenerator = Agent(
    role='Report Generator',
    goal='Compile the findings into a report',
    backstory='You are an expert report generator with a nack of presenting information so that it can be easily understood',
    tools=[search_tool]
)

reportgenerator_task = Task(
    description='Compile report about solar panel providers',
    agent=reportgenerator,
    expected_output='Compile report about solar panel providers in a tabular format.'
)

# create the crew

market_research_crew = Crew(
    agents=[datagatherer,dataanalyzer,reportgenerator],
    tasks=[datagatherer_task,dataanalyzer_task,reportgenerator_task],
    verbose=True
)

result = market_research_crew.kickoff()
print(result)


