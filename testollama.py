from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

llm = ChatOllama(
    model="deepseek-v3.1:671b-cloud",      # or mistral, phi3, llama2, any model installed in Ollama
    temperature=0.2,
)
response = llm.invoke([HumanMessage(content="Hello, world!")])
print(response)