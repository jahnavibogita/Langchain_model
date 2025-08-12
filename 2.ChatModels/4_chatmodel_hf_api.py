from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

# Load environment variables (must contain HUGGINGFACEHUB_API_TOKEN)
load_dotenv()

# Create LLM endpoint
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",

    task="text-generation"
)

# Wrap with LangChain Chat model
model = ChatHuggingFace(llm=llm)

# Invoke the model and store result
result = model.invoke("What is the capital of India?")

# Print response
print(result.content)
