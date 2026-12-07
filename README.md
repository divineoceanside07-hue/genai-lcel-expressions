### Design and Implementation of LangChain Expression Language (LCEL) Expressions

### AIM:
To design and implement a LangChain Expression Language (LCEL) expression that utilizes at least two prompt parameters and three key components (prompt, model, and output parser), and to evaluate its functionality by analyzing relevant examples of its application in real-world scenarios.

### PROBLEM STATEMENT:

Writing a separate prompt and a separate function call for every request is repetitive and hard to scale. Build a LangChain pipeline that takes a reusable prompt template with variables (a subject and a duration), sends it to an LLM, and returns clean text output. The pipeline should handle both a single request and several requests at once, so a beginner-friendly study plan can be generated for any topic without rewriting the code.

### Steps

Step 1: Set up the environment and API key
Load the OpenAI API key from the .env file using load_dotenv(). If it isn't found, getpass asks for it at runtime so the key never has to be hardcoded in the script.

Step 2: Build the three components of the chain

Prompt template: ChatPromptTemplate holds the instruction with placeholders {subject} and {duration}, which get filled in at run time.
Model: ChatOpenAI with gpt-4o-mini and temperature=0.7 generates the plan.
Output parser: StrOutputParser converts the model's response object into a plain string.

Step 3: Connect them with LCEL and run
Join the components using the pipe operator: prompt | model | output_parser. Then run the chain two ways:

invoke() runs a single request (Python programming, 4 weeks).
batch() runs a list of requests in parallel (data structures for 6 weeks, machine learning basics for 3 weeks).
### PROGRAM:
```python
import os
from getpass import getpass
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY") or getpass("Enter your OpenAI API key: ")

prompt = ChatPromptTemplate.from_template(
    "Create a beginner-friendly study plan for learning: {subject}, "
    "lasting {duration}. Give a catchy plan name, then a short weekly "
    "schedule with one line per week. Do not add any extra explanation."
)
model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, api_key=openai_api_key)
output_parser = StrOutputParser()

lcel_chain = prompt | model | output_parser

print("--- Single Invocation Execution ---")
print(lcel_chain.invoke({"subject": "Python programming", "duration": "4 weeks"}))

print("\n--- Parallel Batch Processing Execution ---")
batch_scenarios = [
    {"subject": "data structures", "duration": "6 weeks"},
    {"subject": "machine learning basics", "duration": "3 weeks"},
]
batch_outputs = lcel_chain.batch(batch_scenarios)
for index, response in enumerate(batch_outputs, 1):
    print(f"Study Plan {index}:\n{response}\n")
```

### OUTPUT:

<img width="1902" height="918" alt="Screenshot 2026-12-07 115419" src="https://github.com/user-attachments/assets/7424c66e-900b-4d01-b471-ea76763ea468" />


### RESULT:

The chain printed a plain-text study plan with a catchy name and one line per week, first for the single request (Python programming, 4 weeks), then for both batch requests (data structures, machine learning basics).
