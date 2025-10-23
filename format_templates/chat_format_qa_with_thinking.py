"""
Format template for Q&A data augmented with thinking traces.
Used for final output after thinking validation.
Creates both chat format (messages column) and individual columns.
"""

# Define the messages structure for chat format
messages_template = [
    {
        "role": "system",
        "content": "You are a helpful expert assistant.",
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

# # Define the output structure with individual columns
# output_template = {
#     "question": "{question}",
#     "thinking": "{thinking}",
#     "answer": "{answer}"
# }

# Optional: Fields that can be null
nullable_fields = ["thinking"]