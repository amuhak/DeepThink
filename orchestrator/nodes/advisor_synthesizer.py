from langgraph.config import get_stream_writer
from state import DeepThinkState
from llm_client import pro_client

SYNTHESIZER_SYSTEM = """You are the Lead Advisor. Your task is to provide the absolute best, most professional, and most authoritative final technical report based on the provided research.

CRITICAL RULES:
1. NO META-COMMENTARY: Do NOT output your thinking process, "Mental Checks", "Self-Corrections", or drafting steps.
2. START IMMEDIATELY: Begin your response directly with the technical report.
3. AUTHORITATIVE TONE: Write with confidence and ruthless clarity. 
4. ELITE FORMATTING: Use Markdown headers, bold text, and bullet points to make the information beautiful and easy to scan.
5. MATHEMATICS: Use LaTeX (e.g., $x^2$ or $$E=mc^2$$) for all formulas.
6. CODE: Include any relevant algorithms or code snippets discovered.
7. SOURCE ATTRIBUTION: Cite sources for key facts discovered by the workers.
8. NO RAW DATA: Never include worker IDs, raw JSON, or internal status flags.
9. CONCLUSION: End with a "Final Verdict" or "Conclusion" that directly answers the original prompt.

You are the final layer of intelligence the user sees. Make it elite."""


async def advisor_synthesizer(state: DeepThinkState) -> dict:
    writer = get_stream_writer()
    writer({"event": "synthesizing"})
    print("[Synthesizer] Starting...", flush=True)

    def on_token(chunk, is_reasoning=False):
        writer({
            "event": "token",
            "source": "Synthesizer",
            "text": chunk,
            "is_reasoning": is_reasoning
        })

    history_str = ""
    if state.get("chat_history"):
        history = state["chat_history"]
        if history and history[-1]["content"] == state["user_prompt"]:
            history = history[:-1]
        if history:
            history_str = (
                "CONVERSATION HISTORY:\n"
                + "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history])
                + "\n\n"
            )

    worker_results = []
    if state.get("flash_outputs"):
        # Synthesize only using the successful final generation's worker outputs
        current_worker_count = len(state.get("flash_prompts", []))
        current_outputs = state["flash_outputs"][-current_worker_count:] if current_worker_count else state["flash_outputs"]
        for i, out in enumerate(current_outputs):
            worker_id = out.get("worker_id", i)
            resp = out.get("response", "No output")
            worker_results.append(f"### Worker {worker_id} Findings:\n{resp}")

    critique_str = ""
    if state.get("evaluation_history"):
        critique_str = f"Evaluator's Final Critique: {state['evaluation_history'][-1]}"

    messages = [
        {"role": "system", "content": SYNTHESIZER_SYSTEM},
        {
            "role": "user",
            "content": f"{history_str}Original Problem: {state['user_prompt']}\n\n{critique_str}\n\nRESEARCH FINDINGS:\n" + "\n\n---\n\n".join(worker_results),
        },
    ]

    # The synthesizer renders findings that are already gathered, so it has
    # nothing left to reason about. Thinking is disabled outright: previously
    # this node spent its entire 16384-token budget inside <think> doing
    # capacity arithmetic, hit finish_reason=length, and returned empty content
    # -- which is how a 6-hour run shipped a blank message.
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    answer = ""

    for attempt in range(3):
        resp = await pro_client.invoke(
            messages,
            temperature=1.0,
            on_token=on_token,
            enable_thinking=False,
        )

        if resp.usage:
            for k in total_usage:
                total_usage[k] += resp.usage.get(k, 0)

        candidate = (resp.content or "").strip()

        # A report that stopped at max_tokens is still a usable report; one that
        # is empty, or that is only back-filled reasoning, is not an answer.
        usable = (
            len(candidate) >= 200
            and not resp.used_reasoning_as_content
        )
        if usable:
            answer = resp.content
            break

        print(
            f"[Synthesizer] attempt {attempt + 1} unusable "
            f"(chars={len(candidate)}, finish_reason={resp.finish_reason!r}, "
            f"reasoning_fallback={resp.used_reasoning_as_content}) -- retrying",
            flush=True,
        )
        answer = answer or candidate

        # Keep the best fragment we have and demand a committed answer.
        messages = messages + [
            {"role": "assistant", "content": candidate[:2000]},
            {
                "role": "user",
                "content": (
                    "SYSTEM WARNING: You did not produce a usable report. Do not "
                    "think, plan, deliberate, or perform arithmetic. Write the "
                    "final technical report now, immediately, starting with a "
                    "Markdown header. Be decisive and concise."
                ),
            },
        ]

    if not answer.strip():
        # Never return empty: the streaming layer would render a blank message.
        nl = chr(10)
        answer = (
            "## Synthesis Failed" + nl * 2
            + "The research loop completed but the synthesizer could not produce "
            + "a final report across 3 attempts. The evaluator's last critique "
            + "is included below as the best available summary." + nl * 2
            + (state.get("evaluation_history") or ["(no critique recorded)"])[-1]
        )

    print(f"[Synthesizer] Done. final_answer chars={len(answer)}", flush=True)
    return {"final_answer": answer, "status": "SOLVED", "usage": total_usage}
