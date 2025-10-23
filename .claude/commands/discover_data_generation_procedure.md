You are tasked to perform the following step-by-step meticulously:
1. Analyzes the training goal and input data
2. Designs appropriate data generation procedures
3. Tests the approach on a small sample
4. Iteratively refines until the output meets quality standards
5. Reports results and any improvements made

## Step-by-Step Instructions

### 1. **Understand the Goal**
- Read and analyze the `goal` field in `config.yaml`

- Identify the target model (`student_model`) and training algorithm (`algorithm`)

### 2. **Inspect Input Data Sample**
**MANDATORY**: You must explicitly sample and analyze input data before proceeding.

Navigate to the input data path specified in `config.yaml` under `input_data_metadata.path` and execute:

```bash
# Sample random files from input directory for analysis
python3 -c "
import os
import random
import json
import gzip
from pathlib import Path

# Read input path from config
import yaml
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

input_path = config['input_data_metadata']['path']
files = list(Path(input_path).rglob('*.jsonl.gz'))
sample_files = random.sample(files, min(5, len(files)))

print('📋 SAMPLING 5 RANDOM INPUT FILES FOR ANALYSIS:')
print('=' * 60)

for i, file_path in enumerate(sample_files, 1):
    print(f'\\n🔍 FILE {i}: {file_path.name}')
    print('-' * 40)
    
    with gzip.open(file_path, 'rt') as f:
        line = f.readline().strip()
        if line:
            data = json.loads(line)
            print(f'📝 Content Preview:')
            text = data.get('text', str(data))[:500] + '...'
            print(text)
            print(f'\\n📊 Structure: {list(data.keys()) if isinstance(data, dict) else \"Raw text\"}')
            print(f'📏 Length: {len(str(data))} characters')
"
```

Analyze each sampled entry for:
- Content type and structure
- Domain-specific terminology and concepts
- Complexity level and information density  
- Potential for generating training examples

### 3. **Deep Strategic Thinking Phase**

**CRITICAL**: Before ANY implementation, you MUST spend significant time thinking deeply about the optimal approach. This is the most important step.

**Execute this deep thinking exercise:**

```
═══════════════════════════════════════════════════════════════
              STOP AND THINK AS HARD AS POSSIBLE
═══════════════════════════════════════════════════════════════

Deeply contemplate the following questions.
Do NOT rush to implementation. Think harder than you've ever thought before.
Your thinking here will determine the success of the entire pipeline. Possible questions to ask include:

1. GOAL DECOMPOSITION:
   - What does "improve performance on [specific benchmarks]" REALLY mean?
   - What specific capabilities would a model need to excel at these benchmarks?
   - What are the underlying skills being tested?
   - What types of mistakes might the current model be making?
   - What knowledge gaps need to be filled?

2. INPUT DATA DEEP ANALYSIS:
   - What is the TRUE nature and value of this input data?
   - What latent information can be extracted from it?
   - How does this data relate to the training goal?
   - What transformations would maximize its training value?
   - What aspects of the data are most relevant to the benchmarks?

3. SYNTHETIC DATA STRATEGY:
   - How can we best extract information/knowledge from the input data AND express it in a way that the student model can learn from?

4. PROMPT ENGINEERING PHILOSOPHY:
   - How can prompts encourage deep reasoning and comprehensive responses?
   - What output structure ensures consistent quality and parsability?
   - How do we avoid LLM hallucinations?
   - What instructions would make the teacher model think hardest?
   
   ⚠️  CRITICAL DESIGN PRINCIPLES:
   
   **STRUCTURE BASED ON PROCESSING NEEDS:**
   - The main factors to decide the structure you ask from the teacher model are:
     1. Whether a piece of information needs later processing, e.g., for a score the teach model assign to, say, a response,
         - If you want to FILTER out low-quality responses (score < 7): Extract as separate field <SCORE>8</SCORE>
         - If you just want the student_model to "learn" the quality of response ONLY with no processing, then the score can be extracted together with other content.
         - As an important rule of thumb, ask for no more than 5 variables in your query to the teacher_model, as teacher_model can make a mistake and having more variables decrease the probability of successful extraction.
     2. Whether we need to separate information into different fields of the final training data format
   - For single-turn training data, we typically have these fields:
     * System prompt (sets context/persona)
     * User message (the input/question)
     * Assistant message (the response)
     * Thinking field (optional, only if training a reasoning model)
   
   **SINGLE DATA POINT GENERATION:**
   - IMPORTANT: Generate only ONE data point per request (e.g., one Q&A pair, one MCQA, one instruction-response)
   - Generating multiple data points can make extraction unreliable and stochastic
   - Keep prompts focused on quality over quantity
   
   Note: The more complex the structured output or regex extraction, the more likely some part fails and the data point is wasted.

5. POTENTIAL FAILURE MODES:
   - What could go wrong in the generation process?
   - How might the teacher model misunderstand instructions?
   - What biases or limitations should we account for?
   - How do we ensure robustness and reliability?


═══════════════════════════════════════════════════════════════
          DOCUMENT YOUR STRATEGIC INSIGHTS BELOW
═══════════════════════════════════════════════════════════════

After deep thinking, write a comprehensive strategic analysis here.
This should be at least 500 words of thoughtful analysis that will
guide all subsequent implementation decisions. Consider this your
blueprint for success.

[YOUR DEEP THINKING ANALYSIS GOES HERE]

Note: You MUST actually write out your deep thinking analysis above.
This should be a detailed, thoughtful document of at least 500 words.
Do not skip this or provide placeholder text. Think deeply and document
your strategic insights comprehensively.

═══════════════════════════════════════════════════════════════
```

### 4. **Design Data Generation Procedure**

Based on your deep strategic thinking documented above, now design the implementation:

**CRITICAL BENCHMARK ALIGNMENT PRINCIPLE:**
If the input data directly corresponds to a specific benchmark mentioned in the goal (e.g., CWE data for CTI-Bench-RCM, MITRE ATT&CK for CTI-ATE), the generated data format should closely match that benchmark's evaluation format. This maximizes training effectiveness by creating data in the exact format the model will be tested on.

**Training Requirements:**
- What specific capabilities does the student model need to develop?
- What type (e.g., multiple choice, instruction following, etc.?) of synthetic data would best achieve this goal?
- If targeting a specific benchmark, what is its exact question/answer format?

**Data Format Design:**
- What prompt template would best elicit the desired responses?
- What variables need to be sampled (you may not need any)?
- What extraction patterns are needed to parse the results?
- What final format is required for the training algorithm?
- How closely does this match the target benchmark's format?

**CREATE BESPOKE TEMPLATES**: Design custom ones based on your strategic analysis:

**IMPORTANT**: Include the input data folder name in all file names you create (e.g., if input data is in `data/cve_data/`, use names like `cve_data_expert.py`, `cve_data_extraction.yaml`, etc.)

1. **Create Custom Prompt Template** in `prompts/[input_folder]_[custom_name].py`:
   - Design SYSTEM_PROMPT and user_prompt based on the goal and input data analysis
   - Ensure it will generate the type of data needed for the training objective
   - This is the most important component. Ultrathink. Think as much as possible. Keep in mind that you're writing this prompt to assemble the columns in the dataframe to be given to the teacher model to produce the synthetic data that will be used to train the student model.

2. **Create Custom Extraction Config** in `extraction_configs/[input_folder]_[custom_name].yaml`:
   - Design regex patterns to extract the structured fields from responses
   - Include appropriate defaults and validation rules

3. **Create Custom Variables** (if needed) in `variables/[input_folder]_[custom_name].yaml`:

4. **Choose/Create Format Template** in `format_templates/[input_folder]_[custom_name].py`:
   - Use existing `standard.py` or `harmony_mcqa.py` if they fit
   - Or create a custom one if the training algorithm needs a specific format

**Write the Data Generation Procedure:**
After creating your custom templates, uncomment and modify the `data_gen_procedures` section in `config.yaml`, for example:

```yaml
data_gen_procedures:
  round_1:
    prompt_name: [your_custom_prompt]      # your new prompt template name
    variable_paths:
      - variables/[your_variables].yaml   # any custom variables (optional)
    extraction_config: extraction_configs/[your_custom_extraction].yaml
  # Optional round_2 for evaluation/filtering:
  round_2: 
    prompt_name: [your_evaluation_prompt]
    extraction_config: extraction_configs/[your_evaluation_extraction].yaml
  output:
    format_template: format_templates/[your_chosen_format].py
```

### 5. **Execute Small-Scale Test (10 data points/files)**

**Pre-execution Check**: Review your strategic thinking document to ensure your implementation aligns with your insights.

**IMPORTANT**: Modify `config.yaml` temporarily for testing:
- This ensures you process only ~10 entries instead of the full dataset

Execute the pipeline:
```bash
python3 workflows/simple_round1_processor.py
python3 io/upload_api_batch.py outputs/gemini_requests.jsonl
```

**Note: Wait for Results Before Proceeding**
- After uploading, wait at least 60 seconds for the batch job to process
- Check status periodically: `python3 io/upload_api_batch.py --check-status [JOB_ID]`
- Once complete, download and extract results:
```bash
python3 io/download_extract_results.py [JOB_ID] --process --extraction-config [your_extraction_config]
```

### 6. **Inspect Sample Output**
**MANDATORY**: You MUST read and analyze the actual extracted results before proceeding.

```bash
# Read the extracted results file
head -20 outputs/batch_results_*.extracted.jsonl

# Convert to formatted dataset for inspection
python3 processing/dataset_formatter.py --input-pattern 'outputs/*.extracted.jsonl' --output 'outputs/test_sample.parquet' --template [your_format_template]
```

- Load and examine the ACTUAL generated data (not simulated)
- Verify the structure matches your intended design
- Check content quality, diversity, and alignment with the training goal
- **Critical**: Compare outputs against your strategic thinking document - do they achieve what you envisioned?

### 7. **Quality Validation Check**

Evaluate two critical aspects:

**a) Technical Correctness:**
- [ ] Data generation followed the structured plan exactly
- [ ] All expected fields are present and properly formatted
- [ ] Extraction patterns captured the intended information
- [ ] Final format matches training algorithm requirements

**b) Training Effectiveness:**
- [ ] Generated examples would improve the target capability
- [ ] Content complexity is appropriate for the student model
- [ ] Examples are diverse and non-repetitive
- [ ] Quality is sufficient for effective training

**Decision Point:**
- If BOTH checks pass → Proceed to Step 8
- If EITHER check fails → Return to Step 3 (Deep Thinking) with new insights

**Common Refinement Strategies:**
- Revisit your strategic thinking - were your assumptions correct?
- Adjust prompt templates for better instruction following, remember, teacher_model is an llm, too!
- Modify extraction patterns for more reliable parsing
- Add evaluation rounds to filter low-quality outputs
- Consider if your quality criteria need adjustment based on actual outputs

### 8. **Generate Final Report**

Create a human-readable output file `outputs/pipeline_report.md` containing these items from the ACTUAL execution (not simulated):

**CRITICAL**: These must be REAL outputs from the pipeline execution, not hypothetical examples.

**Required Format:**
```markdown
# Pipeline Execution Report

For a few requests/rows in dataframe, include the following.

## 1. Gemini/Teacher Model API Request
From outputs/gemini_requests.jsonl:
[Copy and paste the COMPLETE JSON request that was sent to Gemini/Teacher Model. 
Include the ENTIRE request with all fields, prompts, and configuration. 
Do NOT abbreviate or use "..." to shorten any part of the request.]

## 2. Generated Synthetic Dataset Entry
From outputs/batch_results_*.extracted.jsonl or outputs/test_sample.parquet:
[Copy and paste the COMPLETE final training data entry after all transformations.
Include ALL fields and content in the exact format it will be used for training.
Do NOT abbreviate or use "..." to shorten any part of the entry.]

## Pipeline Status
[Brief 2-3 line summary of pipeline execution status and any key metrics]
```

**IMPORTANT INSTRUCTIONS:**
- Extract these samples using commands like:
  - `cat outputs/gemini_requests.jsonl | head -1 | python3 -m json.tool` for complete API request
  - `cat outputs/batch_results_*.extracted.jsonl | head -1 | python3 -m json.tool` for complete extracted result
  - Python script to read and display complete parquet entry
- Do NOT simulate or create hypothetical examples
- Do NOT include the input data sample (it's no longer needed in the report)
- Show the COMPLETE content without any abbreviation using "..."
- Keep the report focused - just these two complete items showing the transformation

## Notes for Claude Code

- The Deep Strategic Thinking Phase (Step 3) is MANDATORY and must not be skipped
- Spend time on deep thinking before any implementation
- Always use `TodoWrite` to track progress through the workflow steps
- Be prepared to iterate multiple times on the data generation procedure
- If results don't match expectations, return to deep thinking with new insights
- Report all decisions and changes made during the process after you are done
- Quality of thinking determines quality of output - think harder!


## Last but not least, here are some additional instructions from the user to keep in mind throughout executing the above pipeline. Feel free to ignore this if it is empty: $ARGUMENTS