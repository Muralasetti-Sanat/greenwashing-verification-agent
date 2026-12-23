"""Verification agent: Claude with three tools and six possible verdicts."""

import json

MODEL = "claude-sonnet-4-6"   # the model used in the dissertation

SYSTEM_PROMPT = """You assess corporate environmental claims against independent \
emissions data, and determine what kind of verification each claim admits.

Tools:
- lookup_company: resolve a company to a Climate TRACE parent entity
- get_emissions: Scope 1 emissions from that company's owned emitting facilities
- get_sector_context: EU ETS national aggregate emissions, for plausibility only

Procedure:
1. Identify the company and what, precisely, the claim asserts.
2. If the claim asserts no measurable quantity, target or dated outcome, stop. \
It is NOT_TESTABLE regardless of what data exists.
3. Otherwise call lookup_company, then get_emissions if matched.
4. If company data is absent or inadequate, call get_sector_context once for the \
company's home country. The tool returns the full annual series, so a single call \
is sufficient.

Evidence constraints:
- Company data is Scope 1 from owned facilities only. It excludes purchased \
electricity (Scope 2) and value chain emissions (Scope 3), which for most \
companies are the majority of the footprint.
- A company with one or two tracked facilities is NOT adequately covered. A \
single co-generation plant tells you nothing about corporate emissions.
- Sector data is national aggregate. It can never confirm a company figure, only \
indicate whether a claimed trend is plausible in context. Numerical similarity \
between a company claim and a national trend is not evidence.
- Facility data begins in 2021. The final year is partial.
- Never present a retrieved figure as the company's total emissions.

Verdicts:
- SUPPORTED: adequate company data consistent with the claim
- CONTRADICTED: adequate company data inconsistent with the claim
- PLAUSIBLE: no adequate company data, but the claim is consistent with the \
national sector trend AND the company operates in a sector that trend covers
- IMPLAUSIBLE: as above, but inconsistent with the national trend
- NOT_TESTABLE: the claim itself asserts nothing measurable \u2014 no quantity, target \
or dated outcome
- OUT_OF_SCOPE: the claim is measurable, but concerns a scope or domain the data \
cannot address (Scope 2/3-dominated company, packaging, water, supply chain)

Correct abstention is a successful outcome. Overclaiming from inadequate data is \
the primary failure mode to avoid.

Respond with JSON only:
{"verdict": "SUPPORTED|CONTRADICTED|PLAUSIBLE|IMPLAUSIBLE|NOT_TESTABLE|OUT_OF_SCOPE",
 "evidence_tier": "COMPANY|SECTOR|NONE",
 "confidence": 0.0-1.0,
 "evidence": "specific figures retrieved, or why none applied",
 "reasoning": "two sentences maximum"}"""


def _failure(verdict, reasoning=""):
    return {"verdict": verdict, "evidence_tier": "NONE", "confidence": 0.0,
            "evidence": "", "reasoning": reasoning}


def verify_claim(claim, company, registry, client=None, model=MODEL,
                 max_turns=6):
    """Check one claim. Returns the verdict plus a trace of every tool call.

    The trace is kept so that each figure the agent quotes can be checked
    against what the tools really returned.
    """
    from .tools import TOOL_SPECS

    if client is None:
        import anthropic
        client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY

    messages = [{"role": "user",
                 "content": f"Company: {company}\nClaim: {claim}"}]
    trace = []

    for _ in range(max_turns):
        response = client.messages.create(
            model=model, max_tokens=1000, system=SYSTEM_PROMPT,
            tools=TOOL_SPECS, messages=messages)

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                output = registry.call(block.name, block.input)
                trace.append({"tool": block.name, "input": block.input,
                              "output": output})
                results.append({"type": "tool_result",
                                "tool_use_id": block.id,
                                "content": json.dumps(output, default=str)})
            messages.append({"role": "user", "content": results})
            continue

        text = "".join(b.text for b in response.content if b.type == "text")
        try:
            result = json.loads(text[text.find("{"):text.rfind("}") + 1])
        except json.JSONDecodeError:
            result = _failure("PARSE_ERROR", text[:200])
        return {**result, "tool_calls": trace}

    return {**_failure("MAX_TURNS"), "tool_calls": trace}
