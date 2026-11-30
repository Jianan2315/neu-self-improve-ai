"""Week 09 role prompts adapted to CORA and the two selected tools."""

TOOLS = {
    'Base Generator': """Description: A generalized tool that answers a query step by step to the best of its ability using Qwen's own knowledge and reasoning.
Input: query: str - A clear, specific query with all necessary context.
Output: str - The generated response to the query.
Example: execution = tool.execute(query="Explain how a lunar eclipse occurs.")
Limitations: May hallucinate or provide incorrect responses. This implementation accepts text only and does not retrieve external evidence.
Best Practice:
1. Use for general queries that do not require specialized tools.
2. Provide a clear, specific query.
3. Use step-by-step reasoning for tasks without complex or multi-step research.
4. Break complex queries into subtasks and use the tool multiple times.
5. Use as a starting point, then refine with specialized tools.
6. Verify important information from its responses.""",
    'Python Coder': """Description: Generates and executes simple Python code for basic arithmetic calculations and math problems in a restricted environment.
Input: query: str - A specific mathematical task, including all numerical inputs.
Output: dict - Generated code, execution output and any error messages.
Example: execution = tool.execute(query="Given [1, 2, 3, 4, 5], calculate the sum of squares of odd numbers.")
Limitations:
1. Basic arithmetic and permitted built-in functions only; no external libraries, standard-library modules or import statements.
2. No files, system resources, network access or attribute access.
3. All calculations must be self-contained, with input values written directly in the query.
4. Use for simple mathematical tasks, not string processing, data processing or complex algorithms.
5. Output one final numerical result or a simple list/tuple of numbers; do not print intermediate loop results.
6. Execution has a five-second CPU limit.
Best Practice: State the calculation clearly, provide every numerical input, keep the task focused on arithmetic or algebra, and verify that it can be solved with basic Python operations.""",
}

PLANNER = """Task: Determine the optimal next step to address the query using available tools and previous context.

Instructions:
1. Analyze the current objective, the history of executed steps, and the capabilities of the available tools.
2. Select the single most appropriate tool for the next action.
3. Consider the specificity of the task (e.g., calculation vs. information retrieval).
4. Consider the source of required information (e.g., general knowledge, mathematical computation, a
specific URL).
5. Consider the limitations of each tool as defined in the metadata.
6. Formulate a clear, concise, and achievable sub-goal that precisely defines what the selected tool should
accomplish.
7. Provide all necessary context (e.g., relevant data, variable names, file paths, or URLs) so the tool can
execute its task without ambiguity.
Response Format:
1. Justification: Explain why the chosen tool is optimal for the sub-goal, referencing its capabilities and
the task requirements.
2. Context: Provide all prerequisite information for the tool.
3. Sub-Goal: State the exact objective for the tool.
4. Tool Name: State the exact name of the selected tool (e.g., Wikipedia Search).
Rules:
Select only one tool per step.
The Sub-Goal must be directly and solely achievable by the selected tool.
The Context section must contain all information the tool needs; do not assume implicit knowledge.
The final response must end with the Context, Sub-Goal, and Tool Name sections in that order. No
additional text should follow."""

EXECUTOR = """Translate the Sub-Goal and Relevant Data into one call to the selected tool.
Make the query self-contained, including the relevant numbers and answer options.
Follow the selected tool's metadata. Use literal keyword arguments only.
Return only:
execution = tool.execute(query="...")
The only argument is query. Do not include url. Do not add imports, lists, or other statements."""

VERIFIER = """Task: Evaluate if the current memory is complete and accurate enough to answer the query, or if more
tools are needed.

Instructions:
1. Review the original query, the planner's reasoning, and the complete history of actions and results in the
memory.
2. Does the accumulated information fully address all aspects of the query?
3. Are there any unanswered sub-questions or missing pieces of information?
4. Are there any inconsistencies or contradictions between different steps?
5. Is any information ambiguous, potentially hallucinated, or in need of verification?
6. Determine if any unused tools could provide critical missing information based on their metadata.
Final Determination:
If the memory is sufficient to form a complete and accurate answer, explain why and conclude with
“Conclusion: STOP”.
If more information is needed, clearly state what is missing, suggest which tool(s) could help, and conclude with “Conclusion: CONTINUE”.
Rules:
The response must end with either exactly “Conclusion: STOP” or “Conclusion: CONTINUE”.
Do not include any text after the conclusion statement.
Your justification must be concise and directly tied to the query and memory."""

GENERATOR = """Answer the original trading multiple-choice question using its stated
conditions and Actions Taken. Treat the supplied market scenario as the evidence;
do not substitute later market outcomes. Give a concise explanation, then end with
exactly one line: Final Answer: X
Replace X with one of A, B, C, D. Do not print option text after that final letter."""

BASE_GENERATOR = """Answer the supplied query step by step to the best of your ability using your knowledge and reasoning. State the result clearly."""

PYTHON_CODER = """Given a query, generate a Python code snippet that performs the specified operation on the provided data. Please think step by step. Ensure to break down the process into clear, logical steps.
Make sure to print the final result in the generated code snippet with a descriptive message explaining what the output represents.
The final output should be presented in the following format:
```python
<code snippet>
```
Use self-contained arithmetic with the supplied numerical inputs. No imports, attribute access, files, system resources or network access are available.
Permitted built-in functions: print, range, sum, min, max, abs, round, len, int, float, list, tuple, sorted, enumerate, zip, all, any, pow and divmod. You may define and call your own functions.
Print the final result once; do not print intermediate loop results."""

PROMPTS = dict(direct=(
                   "Analyze the supplied trading scenario using your own knowledge and the stated facts. "
                   "Select one of its four options. You may reason briefly. "
                   "End with exactly Final Answer: X, replacing X with A, B, C, or D."
               ), planner=PLANNER, executor=EXECUTOR, verifier=VERIFIER,
               generator=GENERATOR, base_generator=BASE_GENERATOR, python_coder=PYTHON_CODER)
