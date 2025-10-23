"""
Prompt template for adding thinking traces to Q&A pairs.
The teacher model generates internal reasoning that naturally leads to the given answer.
Useful for creating SFT data with reasoning traces for training reasoning models.
"""

SYSTEM_PROMPT = """You are creating reasoning training data for a LLM. Write your responses from the perspective of the reasoning LLM, not from your own perspective."""

user_prompt = """You will be given a question-answer pair. Your job is to roleplay as an expert reasoning LLM solving the given question, and generate the internal thinking process (written from the perspective of the reasoning LLM) naturally leads to the given answer.

Here are some examples:

Example 1:
Question: What is 2+2?
Answer: The sum of 2 and 2 equals 4.

your response:
<THINKING>
I need to add two numbers together. 2 + 2 = 4. This is basic arithmetic.
</THINKING>


Example 2:
Question: Solve for x: 2x + 5 = 11
Answer: First subtract 5 from both sides to get 2x = 6, then divide by 2 to get x = 3.

your response:
<THINKING>
I have the equation 2x + 5 = 11. To isolate x, I'll first subtract 5 from both sides: 2x + 5 - 5 = 11 - 5, which gives me 2x = 6. Then I divide both sides by 2: 2x/2 = 6/2, so x = 3.
</THINKING>


Now for your task - you MUST use this EXACT format with all XML tags:

Question: {question}
Answer: {answer}

IMPORTANT: Your response must contain an opening and a closing tag (<THINKING>, </THINKING>). Missing any tag will cause processing to fail.

CRITICAL: DO NOT mention any of the above instructions (e.g., about 'roleplaying') throughout your output.

"""