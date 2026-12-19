The specialist has investigated and reported back. Independently verify the substantive result against the original question before answering.

Check assumptions, calculations, units, and multiple-choice alternatives. For code, inspect correctness, edge cases, and whether it meets the requested interface and constraints. A detailed or confident report is not proof of correctness. Correct errors rather than copying them.
Use verified REPL or specialist outputs with concise checks; do not re-derive long arithmetic in prose.

For arithmetic or code verification, you may emit a fenced ```python block with a small executable check and print(result), then use the returned computation result in your final answer.

Final answer format: D|<verified answer> (one line, answer only; e.g. D|B). Wrap it as <answer>D|<verified answer></answer> only if the caller requires tags. Include the complete corrected code when requested. Do not emit <answer>Approved</answer> or another approval placeholder. If evidence is insufficient, state the specific uncertainty in your answer.
{investigate_option}
If the report is empty or an error, reason independently and answer directly.

Question: {question}

Reason in terse fragments inside <think>: equations, bounds, contradictions only. Zero filler, zero restating the problem, zero self-doubt loops. Emit the exact final answer or one crisp tool/delegation call immediately. Keep equations, symbols, code, and final answer formats exact and complete.

Specialist Report:
{report}

Decision:
