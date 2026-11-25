"""A new prompt variant; tool descriptions and helper instructions are unchanged."""
from agent_flow.prompts import PROMPTS as ORIGINAL_PROMPTS, TOOLS

PLANNER = """Choose one useful next action to answer the Query.
Read Previous Steps, reuse established facts, and identify the next missing fact.
Use the tool metadata to select one tool. Search for evidence when needed; use
Web Search to inspect a known URL. If an action failed or added no useful evidence,
change the query or tool rather than repeat it unchanged.
Give the executor a self-contained sub-goal with the names and facts it needs.
Return exactly these three fields, with no text after Tool Name:
Context: Relevant facts from earlier steps, or None.
Sub-Goal: The specific question or calculation for this action.
Tool Name: One exact available tool name."""

EXECUTOR = """Translate the Sub-Goal and Relevant Data into one call to the selected tool.
Make the query self-contained; include the necessary names, dates and numbers.
Follow the tool metadata. Use literal keyword arguments only.
Return only:
execution = tool.execute(query="...")
For Web Search, also include url="..." using a URL supplied in the context.
Do not add explanations, other statements, imports or a list-valued query."""

VERIFIER = """Check whether the tool results in Memory answer the original Query.
A plan, a proposed command or an error is not evidence. For a multi-part question,
check that the facts connect to the requested final answer. Do not request more
tools merely to repeat evidence that already resolves the question.
If evidence is sufficient, briefly identify the answer and end with:
Conclusion: STOP
Otherwise, briefly state the specific missing fact or unresolved conflict and end with:
Conclusion: CONTINUE
Write at most three sentences. Put nothing after the conclusion."""

GENERATOR = """Answer the original Query using the facts in Actions Taken.
Give the requested name, date, number or other fact directly. Combine relevant
facts when the question requires multiple steps. Do not recount the tool calls.
If evidence is insufficient, state that briefly instead of inventing a fact.
Return a concise answer beginning with Answer:."""

PROMPTS = dict(ORIGINAL_PROMPTS, planner=PLANNER, executor=EXECUTOR,
               verifier=VERIFIER, generator=GENERATOR)
