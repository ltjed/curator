#!/usr/bin/env python3
"""
Prompt template for extracting multiple MCQAs from text.
Designed to work with extraction_configs/list_extraction_example.yaml

This template demonstrates list extraction mode where a single chunk
can generate multiple MCQA items. Each item will get a
compound row ID (e.g., chunk_00000001_000, chunk_00000001_001, etc.)

Usage:
    Used with extraction_mode: list in the extraction config
    Each <ITEM> block becomes a separate row in the output DataFrame
"""

SYSTEM_PROMPT = """You are an expert at extracting knowledge from technical documentation.
Your task is to create multiple-choice questions that test understanding of ALL the important information from the given text.
Each MCQ should test something specific and valuable from the text."""

user_prompt = """Extract ALL important knowledge from the following text as multiple-choice questions.

text:
{text}

For EACH distinct piece of knowledge, create an MCQ in this EXACT format:

<ITEM>
<QUESTION>A specific question that tests understanding of this topic. Include all 4 options (A, B, C, D) directly in this tag.

A) First option
B) Second option
C) Third option
D) Fourth option</QUESTION>
<ANSWER>X</ANSWER>
</ITEM>

Where X is the single letter (A, B, C, or D) of the correct answer.

Guidelines:
- Generate no more than 10 MCQs depending on content richness
- Each MCQ must be completely self-contained - include enough context in the question so it can be understood without referring to other questions or the source text
- DO NOT include clauses like "According to the text..." in your questions, since the text is not available to the model you are writing training data for
- Make distractors (wrong options) plausible but clearly incorrect based on the text
- The correct answer should be unambiguous based on the source text
- Prioritize extraction of these key knowledge types when present:
  * Definitions and core concepts
  * Relationships and mappings between entities
  * Prerequisites, conditions, or requirements
  * Procedures, processes, or workflows
  * Impact, consequences, or outcomes
  * Technical details that distinguish one entity from another
  * Best practices or recommendations
- Cover different aspects if space allows: definitions, procedures, warnings, best practices, etc.

CRITICAL FORMAT REQUIREMENTS:
- The QUESTION tag must contain the question AND all 4 options (A, B, C, D)
- The ANSWER tag must contain ONLY a single letter (A, B, C, or D)
- Do not use any other format

Output multiple <ITEM>...</ITEM> blocks, one for each distinct piece of knowledge."""
