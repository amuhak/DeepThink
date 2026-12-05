import os
import json
import re
import time
import httpx
import openai
from openai import AsyncOpenAI


class ToolCallStreamFilter:
    def __init__(self, on_token_callback):
        self.on_token = on_token_callback
        self.state = "NORMAL"  # "NORMAL", "CHECKING_START", "BUFFERING_BLOCK", "CHECKING_END"
        self.buffer = ""
        self.block_buffer = ""
        self.in_think_block = False

    def process(self, text: str, is_reasoning: bool):
        if not self.on_token:
            return

        for char in text:
            effective_reasoning = is_reasoning or self.in_think_block
            
            if self.state == "NORMAL":
                if char == "<":
                    self.state = "CHECKING_START"
                    self.buffer = "<"
                else:
                    self.on_token(char, effective_reasoning)

            elif self.state == "CHECKING_START":
                self.buffer += char
                target_tool = "<tool_call>"
                target_think = "<think>"
                target_end_think = "</think>"
                
                if target_tool.startswith(self.buffer):
                    if self.buffer == target_tool:
                        self.state = "BUFFERING_BLOCK"
                        self.block_buffer = "<tool_call>"
                        self.buffer = ""
                elif target_think.startswith(self.buffer):
                    if self.buffer == target_think:
                        self.in_think_block = True
                        self.state = "NORMAL"
                        self.buffer = ""
                elif target_end_think.startswith(self.buffer):
                    if self.buffer == target_end_think:
                        self.in_think_block = False
                        self.state = "NORMAL"
                        self.buffer = ""
                elif not (target_tool.startswith(self.buffer) or target_think.startswith(self.buffer) or target_end_think.startswith(self.buffer)):
                    for c in self.buffer:
                        self.on_token(c, effective_reasoning)
                    self.state = "NORMAL"
                    self.buffer = ""

            elif self.state == "BUFFERING_BLOCK":
                self.block_buffer += char
                if char == "<":
                    self.state = "CHECKING_END"
                    self.buffer = "<"

            elif self.state == "CHECKING_END":
                self.block_buffer += char
                self.buffer += char
                target = "</tool_call>"
                if target.startswith(self.buffer):
                    if self.buffer == target:
                        full_block = self.block_buffer
                        inner_content = self.block_buffer[11:-12].strip()
                        is_tool_call = False
                        try:
                            parsed = json.loads(inner_content)
                            if isinstance(parsed, dict) and "name" in parsed:
                                is_tool_call = True
                        except Exception:
                            pass
                        
                        if not is_tool_call and ("<<function=" in inner_content or '{"name":' in inner_content.replace(" ", "")):
                            is_tool_call = True
                            
                        if not is_tool_call:
                            # Flush the entire block because it is literal explanation/text
                            for c in full_block:
                                self.on_token(c, effective_reasoning)
                        
                        self.buffer = ""
                        self.block_buffer = ""
                        self.state = "NORMAL"
                else:
                    if char == "<":
                        self.buffer = "<"
                        self.state = "CHECKING_END"
                    else:
                        self.buffer = ""
                        self.state = "BUFFERING_BLOCK"

    def flush(self, is_reasoning: bool = False):
        effective_reasoning = is_reasoning or getattr(self, "in_think_block", False)
        if self.state == "CHECKING_START" and self.buffer:
            for c in self.buffer:
                self.on_token(c, effective_reasoning)
        elif self.state in ["BUFFERING_BLOCK", "CHECKING_END"]:
            for c in self.block_buffer + self.buffer:
                self.on_token(c, effective_reasoning)
        self.buffer = ""
        self.block_buffer = ""
        self.state = "NORMAL"


PRO_LLM_URL = os.environ.get("PRO_LLM_URL", "https://llm.amuhak.com/v1")
FLASH_LLM_URL = os.environ.get("FLASH_LLM_URL", "https://llm.prnt.ink/v1")
FALLBACK_LLM_URL = os.environ.get("FALLBACK_LLM_URL", "http://llm.prnt.ink/v1").strip()
PRO_MODEL = os.environ.get("PRO_MODEL", "unsloth/Qwen3.6-27B")
FLASH_MODEL = os.environ.get("FLASH_MODEL", "unsloth/Qwen3.6-27B")
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "").strip()
PRIMARY_COOLDOWN_SECONDS = float(os.environ.get("PRIMARY_COOLDOWN_SECONDS", "60"))
FLASH_TIMEOUT = int(os.environ.get("FLASH_TIMEOUT_SECONDS", "180"))
# Max silence between streamed chunks before a call is considered hung. Must
# comfortably exceed prompt-prefill time for the largest prompt the agent
# builds, or healthy calls get killed and retried during prefill.
STALL_TIMEOUT = int(os.environ.get("FLASH_STALL_SECONDS", "600"))
# Output budget per call. Configurable so the truncation-recovery path can
# be exercised deliberately with a small value.
MAX_TOKENS = int(os.environ.get("FLASH_MAX_TOKENS", "16384"))


class LLMResponse:
    def __init__(
        self,
        content: str,
        timed_out: bool = False,
        partial: str = "",
        usage: dict | None = None,
        tool_calls: list[dict] = None,
        reasoning_content: str = "",
        finish_reason: str = "",
        used_reasoning_as_content: bool = False,
    ):
        self.content = content
        self.timed_out = timed_out
        self.partial = partial
        self.usage = usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.tool_calls = tool_calls or []
        self.reasoning_content = reasoning_content
        # "length" means llama.cpp stopped at max_tokens: whatever is in
        # content is a fragment, not a finished answer.
        self.finish_reason = finish_reason
        self.truncated = finish_reason == "length"
        # True when `content` is not a real answer at all: the model spent its
        # whole budget in <think> and we back-filled content from reasoning.
        # Callers that need a presentable answer must retry rather than ship it.
        self.used_reasoning_as_content = used_reasoning_as_content


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: int = 180,
        stall_timeout: int | None = None,
        fallback_url: str | None = FALLBACK_LLM_URL,
        fallback_model: str | None = FALLBACK_MODEL,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Requests here stream, so httpx `read` is the gap allowed BETWEEN
        # chunks, not a budget for the whole generation. llama.cpp sends nothing
        # while it prefills, and prefill is slow for the big prompts this agent
        # builds: ~285 tok/s measured, so a 22k-token prompt is ~80s of silence
        # on an idle box and well past 120s once slots are contended. Sizing
        # this like a per-call budget is what made long requests die mid-answer.
        self.stall_timeout = stall_timeout or STALL_TIMEOUT
        self.fallback_url = fallback_url.rstrip("/") if fallback_url else ""
        self.fallback_model = fallback_model or self.model
        self._primary_down_until = 0.0

        has_distinct_fallback = bool(self.fallback_url and self.fallback_url != self.base_url)
        api_key = os.environ.get("OPENAI_API_KEY", "dummy")

        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=api_key,
            max_retries=0 if has_distinct_fallback else 2,
            http_client=httpx.AsyncClient(
                timeout=httpx.Timeout(
                    None,
                    read=float(self.stall_timeout),
                    connect=5.0 if has_distinct_fallback else 10.0,
                ),
                limits=httpx.Limits(max_connections=10),
            ),
        )
        self.fallback_client = (
            AsyncOpenAI(
                base_url=self.fallback_url,
                api_key=os.environ.get("FALLBACK_API_KEY", api_key),
                http_client=httpx.AsyncClient(
                    timeout=httpx.Timeout(
                        None,
                        read=float(self.stall_timeout),
                        connect=10.0,
                    ),
                    limits=httpx.Limits(max_connections=10),
                ),
            )
            if has_distinct_fallback
            else None
        )

    async def _open_stream(self, kwargs: dict):
        use_fallback = (
            self.fallback_client is not None
            and time.monotonic() < self._primary_down_until
        )
        if not use_fallback:
            try:
                return await self.client.chat.completions.create(**kwargs), False
            except (
                openai.APIConnectionError,
                openai.APITimeoutError,
                httpx.TransportError,
                httpx.TimeoutException,
            ) as e:
                if self.fallback_client is None:
                    raise
                self._primary_down_until = time.monotonic() + PRIMARY_COOLDOWN_SECONDS
                print(
                    f"[LLM Client] Primary {self.base_url} unreachable ({e}); "
                    f"falling back to {self.fallback_url} for {PRIMARY_COOLDOWN_SECONDS:.0f}s",
                    flush=True,
                )
            except openai.APIStatusError as e:
                if self.fallback_client is None or e.status_code < 500:
                    raise
                self._primary_down_until = time.monotonic() + PRIMARY_COOLDOWN_SECONDS
                print(
                    f"[LLM Client] Primary {self.base_url} returned HTTP {e.status_code}; "
                    f"falling back to {self.fallback_url} for {PRIMARY_COOLDOWN_SECONDS:.0f}s",
                    flush=True,
                )

        fb_kwargs = {**kwargs, "model": self.fallback_model}
        try:
            return await self.fallback_client.chat.completions.create(**fb_kwargs), True
        except Exception as e:
            # Raised before the caller's `using_fallback` is assigned, so tag it
            # or the caller blames the primary for a fallback failure.
            e.from_fallback = True
            raise

    async def invoke(
        self,
        messages: list[dict],
        tools: list[dict] = None,
        tool_choice: str = None,
        temperature: float = None,
        on_token=None,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return await self._request(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            on_token=on_token,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
        )

    async def invoke_json(
        self,
        messages: list[dict],
        temperature: float = None,
        on_token=None,
    ) -> LLMResponse:
        resp = await self._request(
            messages=messages,
            temperature=temperature,
            on_token=on_token,
            response_format={"type": "json_object"},
        )
        # A node that spent its whole budget in <think> returns either a cut-off
        # object or back-filled reasoning. Either way the caller's json.loads
        # fails and it silently degrades -- the evaluator falls back to RETRY,
        # the planner to two generic prompts. Retry once with thinking off: the
        # model has already reasoned, and emitting the object needs no
        # deliberation.
        if resp.truncated or resp.used_reasoning_as_content:
            print(
                f"[LLM Client] JSON response unusable "
                f"(finish_reason={resp.finish_reason!r}, "
                f"reasoning_fallback={resp.used_reasoning_as_content}) -- "
                f"retrying with thinking disabled",
                flush=True,
            )
            retry = await self._request(
                messages=messages,
                temperature=temperature,
                on_token=on_token,
                response_format={"type": "json_object"},
                enable_thinking=False,
            )
            if retry.content and not retry.used_reasoning_as_content:
                return retry
        return resp

    async def _request(
        self,
        messages: list[dict],
        tools: list[dict] = None,
        tool_choice: str = None,
        temperature: float = None,
        on_token=None,
        response_format: dict = None,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        # Build standard chat completion parameters with minimal explicit overrides
        kwargs = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or MAX_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        if temperature is not None:
            kwargs["temperature"] = temperature
        if response_format is not None:
            kwargs["response_format"] = response_format
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        # Qwen3 thinks by default. A node that only has to render already-gathered
        # findings has nothing to reason about, and letting it think risks it
        # burning the entire output budget inside <think> and returning empty
        # content. llama.cpp takes the switch via the chat template.
        if enable_thinking is not None:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": enable_thinking}
            }

        debug_mode = os.environ.get("DEBUG_LLM", "0") == "1"
        if debug_mode:
            print(f"[LLM Client] URL: {self.base_url}/chat/completions")
            print(f"[LLM Client] Model: {self.model}")
            print(f"[LLM Client] Messages count: {len(messages)}")

        for attempt in range(3):
            using_fallback = False
            try:
                content = ""
                reasoning = ""
                tool_calls = []
                usage = None
                finish_reason = ""

                stream_filter = ToolCallStreamFilter(on_token) if on_token else None
                on_token_fn = stream_filter.process if stream_filter else None

                stream, using_fallback = await self._open_stream(kwargs)
                async for chunk in stream:
                    if not chunk.choices:
                        if hasattr(chunk, "usage") and chunk.usage:
                            usage = chunk.usage.model_dump()
                        continue

                    if chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason
                    delta = chunk.choices[0].delta
                    new_content = delta.content or ""
                    
                    # Capture reasoning content (handles OpenAI o1/o3 and Qwen models)
                    new_reasoning = ""
                    if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                        new_reasoning = delta.reasoning_content
                    elif delta.model_extra and "reasoning_content" in delta.model_extra:
                        new_reasoning = delta.model_extra["reasoning_content"] or ""

                    content += new_content
                    reasoning += new_reasoning

                    if on_token_fn:
                        if new_reasoning:
                            on_token_fn(new_reasoning, True)
                        if new_content:
                            on_token_fn(new_content, False)

                    # Stream & accumulate tool calls
                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            idx = tc.index
                            while len(tool_calls) <= idx:
                                tool_calls.append({
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""}
                                })
                            curr = tool_calls[idx]
                            if tc.id:
                                curr["id"] = tc.id
                            if tc.type:
                                curr["type"] = tc.type
                            if tc.function:
                                if tc.function.name:
                                    curr["function"]["name"] = tc.function.name
                                if tc.function.arguments:
                                    curr["function"]["arguments"] += tc.function.arguments

                if stream_filter:
                    stream_filter.flush(is_reasoning=False)

                import re
                custom_tc_pattern = r"<tool_call>(.*?)</tool_call>"
                for match in re.finditer(custom_tc_pattern, content, flags=re.DOTALL):
                    inner_text = match.group(1).strip()
                    try:
                        parsed = json.loads(inner_text)
                        if isinstance(parsed, dict) and "name" in parsed:
                            tool_calls.append({
                                "id": "call_" + str(len(tool_calls)),
                                "type": "function",
                                "function": {
                                    "name": parsed["name"],
                                    "arguments": json.dumps(parsed.get("arguments", {}))
                                }
                            })
                    except Exception:
                        if "<<function=" in inner_text or '{"name":' in inner_text.replace(" ", ""):
                            name_match = re.search(r"<<function=([^>]+)>", inner_text)
                            if name_match:
                                func_name = name_match.group(1)
                                args = {}
                                param_pattern = r"<<parameter=([^>]+)>\n(.*?)\n<</parameter>"
                                for p_match in re.finditer(param_pattern, inner_text, flags=re.DOTALL):
                                    args[p_match.group(1)] = p_match.group(2).strip()
                                
                                tool_calls.append({
                                    "id": "call_" + str(len(tool_calls)),
                                    "type": "function",
                                    "function": {
                                        "name": func_name,
                                        "arguments": json.dumps(args)
                                    }
                                })
                                
                used_reasoning_as_content = False
                if len(content.strip()) < 10 and reasoning.strip():
                    content = reasoning
                    used_reasoning_as_content = True

                def clean_tool_calls(text: str, actual_tool_calls: list[dict]) -> str:
                    if not actual_tool_calls:
                        return text
                    pattern = r"<tool_call>(.*?)</tool_call>"
                    def replace_fn(match):
                        inner_text = match.group(1).strip()
                        try:
                            parsed = json.loads(inner_text)
                            parsed_name = parsed.get("name")
                            parsed_args = parsed.get("arguments", {})
                            if isinstance(parsed_args, str):
                                try:
                                    parsed_args = json.loads(parsed_args)
                                except Exception:
                                    pass
                            for tc in actual_tool_calls:
                                func_data = tc.get("function", {})
                                if parsed_name == func_data.get("name"):
                                    actual_args = func_data.get("arguments", {})
                                    if isinstance(actual_args, str):
                                        try:
                                            actual_args = json.loads(actual_args)
                                        except Exception:
                                            pass
                                    if parsed_args == actual_args:
                                        return ""
                        except Exception:
                            if "<<function=" in inner_text or '{"name":' in inner_text.replace(" ", ""):
                                return ""
                        return match.group(0)
                    return re.sub(pattern, replace_fn, text, flags=re.DOTALL)

                content = clean_tool_calls(content, tool_calls)
                reasoning = clean_tool_calls(reasoning, tool_calls)

                return LLMResponse(
                    content=content,
                    timed_out=False,
                    usage=usage,
                    tool_calls=tool_calls,
                    reasoning_content=reasoning,
                    finish_reason=finish_reason,
                    used_reasoning_as_content=used_reasoning_as_content,
                )

            except (
                openai.APIConnectionError,
                openai.APITimeoutError,
                httpx.TransportError,
                httpx.TimeoutException,
            ) as e:
                using_fallback = using_fallback or getattr(e, "from_fallback", False)
                if using_fallback:
                    print(
                        f"[LLM Client] Fallback {self.fallback_url} failed "
                        f"(attempt {attempt + 1}/3): {(e.__cause__ or e)!r}",
                        flush=True,
                    )
                if not using_fallback and self.fallback_client is not None:
                    self._primary_down_until = time.monotonic() + PRIMARY_COOLDOWN_SECONDS
                    print(
                        f"[LLM Client] Primary stream failed ({e}); switching to fallback {self.fallback_url}",
                        flush=True,
                    )
                    continue
                if using_fallback:
                    self._primary_down_until = 0.0
                if attempt == 2:
                    return LLMResponse(
                        content="",
                        timed_out=True,
                        partial=f"Connection/timeout on all attempts: {e}",
                    )
                continue
            except Exception as e:
                return LLMResponse(
                    content=f"[WORKER ERROR: {str(e)}]",
                    timed_out=False,
                    partial=f"Error: {str(e)}",
                )

        return LLMResponse(
            content="",
            timed_out=True,
            partial="All attempts failed",
        )

    async def close(self):
        pass


pro_client = LLMClient(PRO_LLM_URL, PRO_MODEL, timeout=FLASH_TIMEOUT)
flash_client = LLMClient(FLASH_LLM_URL, FLASH_MODEL, timeout=FLASH_TIMEOUT)