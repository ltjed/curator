#!/usr/bin/env python3
"""
Prompt template for extracting multiple Q&A pairs from text.
Designed to work with extraction_configs/list_extraction_example.yaml

This template demonstrates list extraction mode where a single chunk
can generate multiple output items (Q&A pairs). Each item will get a
compound row ID (e.g., chunk_00000001_000, chunk_00000001_001, etc.)

Usage:
    Used with extraction_mode: list in the extraction config
    Each <ITEM> block becomes a separate row in the output DataFrame
"""

SYSTEM_PROMPT = """You are an expert at extracting knowledge from technical documentation.
Your task is to create multiple question-answer pairs that capture ALL the important information from the given text.
Each Q&A pair should teach something specific and valuable from the text."""

user_prompt = """Extract ALL important knowledge from the following text as question-answer pairs.

text:
{text}

For EACH distinct piece of knowledge, create a Q&A pair in this format:

<ITEM>
<QUESTION>A specific question that someone might ask about this topic</QUESTION>
<ANSWER>A comprehensive answer based on the text</ANSWER>
</ITEM>

Guidelines:
- Generate no more than 20 Q&A pairs depending on content richness
- Each Q&A pair must be completely self-contained - the question should include enough context so it can be understood and answered without referring to other Q&A pairs or external context
- DO NOT include clauses like "According to the text..." in your questions, since the text is not available to the model you are writing training data for
- Prioritize extraction of these key knowledge types when present:
  * Definitions and core concepts
  * Relationships and mappings between entities
  * Prerequisites, conditions, or requirements
  * Procedures, processes, or workflows
  * Impact, consequences, or outcomes
  * Technical details that distinguish one entity from another
  * Best practices or recommendations
- Answers should be detailed and include brief justifications or explanations for why the answer is correct
- When providing an answer, include:
  * A brief explanation or justification (1-2 sentences)
  * The direct answer to the question
- Cover different aspects if space allows and the text is rich: definitions, procedures, warnings, best practices, etc.

Output multiple <ITEM>...</ITEM> blocks, one for each distinct piece of knowledge."""
