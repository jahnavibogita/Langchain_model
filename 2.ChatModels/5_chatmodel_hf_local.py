from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from transformers import pipeline

# Load environment variables
load_dotenv()

# Create Hugging Face pipeline
pipe = pipeline(
    model="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    max_length=512,      # Use max_length instead of max_tokens
    temperature=0.7
)

# Wrap with HuggingFacePipeline
llm = HuggingFacePipeline(pipeline=pipe)

# Create Chat Model
model = ChatHuggingFace(llm=llm)

# Invoke the model
result = model.invoke("What is the capital of India?")

# Print result
print(result.content)
