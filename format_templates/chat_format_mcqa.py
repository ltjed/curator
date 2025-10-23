"""
Harmony format template for multiple-choice questions with thinking fields.
Variables available: {system_prompt}, {question}, {answer}, {thinking}

This template is designed for MCQA data where:
- system_prompt: A simple one-sentence prompt (extracted from the data)
- question: Contains the full multiple-choice question with options A-D
- answer: Contains just the letter answer (A, B, C, or D)
- thinking: Contains the reasoning for why that answer is correct
"""

messages_template = [
    {
        "role": "system",
        "content": "{system_prompt}",  # Uses system_prompt from extracted data
        "thinking": None
    },
    {
        "role": "user",
        "content": "{question}",
        "thinking": None
    },
    {
        "role": "assistant",
        "content": "{answer}",
        "thinking": "{thinking}"
    }
]

# Default system prompt if the extracted one is missing/null
default_values = {
    "system_prompt": "You are an expert assistant. Answer the following multiple-choice question by selecting the correct option (A, B, C, or D)."
}

# Define which fields can be None/null
nullable_fields = ["system_prompt"]

# Optional: Map field names if they differ from variable names
# This helps when the extracted data has different field names
field_mapping = {
    "question": "question",  # Maps to <QUESTION> tag
    "answer": "answer",      # Maps to <ANSWER> tag  
    "thinking": "thinking"   # Maps to <THINKING> tag
}