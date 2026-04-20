# ClaimSnap LangChain Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild ClaimSnap as a working LangChain agent pipeline that processes insurance claims through intake validation and fraud detection, returning accept/decline decisions via a FastAPI endpoint.

**Architecture:** Two-agent sequential pipeline orchestrated by LangGraph. Agent 1 (Intake & Validation) normalizes raw claims and looks up policy data via tools. Agent 2 (Coverage & Fraud Detection) applies coverage rules and a 6-point fraud rubric, then routes decisions. FastAPI exposes a single `/claims/process` endpoint.

**Tech Stack:** Python 3.11+, LangChain + LangGraph, Anthropic Claude (via langchain-anthropic), FastAPI, Pydantic v2, pytest

---

## File Structure

```
ClaimSnap/
├── app/
│   ├── __init__.py                  # Package init
│   ├── main.py                      # FastAPI app + /claims/process endpoint
│   ├── config.py                    # Pydantic Settings (replaces old config.py)
│   ├── models.py                    # All Pydantic models (input, output, intermediate)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── policies.py              # Policy lookup data + get_policy_data()
│   │   └── claims.py                # Test claims data + get_claims_history()
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── policy_tools.py          # LangChain tool: get_policy_data
│   │   └── claims_tools.py          # LangChain tool: get_claims_history
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── intake_agent.py          # Agent 1: Intake & Validation
│   │   └── fraud_agent.py           # Agent 2: Coverage & Fraud Detection
│   └── pipeline.py                  # LangGraph pipeline: Agent1 → Agent2
├── tests/
│   ├── __init__.py
│   ├── conftest.py                  # Shared fixtures
│   ├── test_models.py               # Pydantic model tests
│   ├── test_data.py                 # Data lookup function tests
│   ├── test_tools.py                # LangChain tool tests
│   ├── test_intake_agent.py         # Agent 1 tests
│   ├── test_fraud_agent.py          # Agent 2 tests
│   ├── test_pipeline.py             # End-to-end pipeline tests
│   └── test_api.py                  # FastAPI endpoint tests
├── requirements.txt                 # Updated dependencies
├── PRD.md                           # Product requirements (already exists)
├── .env.example                     # Updated env template
└── config.py                        # OLD — will be deleted
```

---

### Task 1: Project Setup & Dependencies

**Files:**
- Create: `requirements.txt` (overwrite existing)
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `.env.example` (overwrite existing)
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Update requirements.txt**

```
# Agent framework
langchain>=0.3.0
langchain-anthropic>=0.3.0
langgraph>=0.3.0

# API
fastapi>=0.115.0
uvicorn>=0.32.0

# Config & validation
pydantic>=2.0.0
pydantic-settings>=2.0.0
python-dotenv>=1.0.0

# Testing
pytest>=8.0.0
pytest-asyncio>=0.24.0
httpx>=0.27.0
```

- [ ] **Step 2: Update .env.example**

```bash
# Anthropic
ANTHROPIC_API_KEY=

# Model (optional override)
# MODEL_NAME=claude-sonnet-4-20250514
```

- [ ] **Step 3: Create app/__init__.py**

```python
```

(Empty file — just makes it a package.)

- [ ] **Step 4: Create app/config.py**

```python
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""
    model_name: str = "claude-sonnet-4-20250514"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
```

- [ ] **Step 5: Create tests/__init__.py and tests/conftest.py**

`tests/__init__.py`:
```python
```

`tests/conftest.py`:
```python
import os
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
```

- [ ] **Step 6: Install dependencies and verify**

Run:
```bash
pip install -r requirements.txt
```

Expected: All packages install successfully.

Run:
```bash
python -c "from app.config import settings; print(settings.model_name)"
```

Expected: `claude-sonnet-4-20250514`

- [ ] **Step 7: Commit**

```bash
git add app/__init__.py app/config.py tests/__init__.py tests/conftest.py requirements.txt .env.example
git commit -m "feat: project setup with LangChain deps and config"
```

---

### Task 2: Pydantic Models

**Files:**
- Create: `app/models.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write the failing test**

`tests/test_models.py`:
```python
from app.models import (
    ClaimSubmission,
    PolicyData,
    StructuredClaim,
    CoverageDetermination,
    FraudIndicator,
    FraudAssessment,
    RoutingDecision,
    AuditTrail,
    ClaimDecision,
)


def test_claim_submission_parses_pipe_separated_exclusions():
    raw = {
        "claim_id": "CLM-001",
        "policy_id": "POL-1001",
        "policyholder_name": "Sarah Chen",
        "policyholder_email": "sarah@test.com",
        "policyholder_phone": "+1-555-0001",
        "policyholder_address": "123 Main St",
        "policy_type": "health",
        "policy_status": "active",
        "policy_start_date": "2025-06-01",
        "policy_end_date": "2026-05-31",
        "coverage_limit": "50000.00",
        "deductible": "500.00",
        "exclusions": "cosmetic procedures|experimental treatments",
        "claim_type": "medical",
        "loss_date": "2026-01-10",
        "loss_description": "Fractured wrist",
        "claimed_amount": "12450.00",
        "currency": "USD",
        "claim_submission_date": "2026-01-12",
        "past_claims_count": "0",
        "past_claims_total_amount": "0.00",
        "evidence_ids": "EV-IMG-0001|EV-DOC-0001",
        "evidence_types": "photo|document",
        "evidence_descriptions": "X-ray|ER summary",
    }
    claim = ClaimSubmission(**raw)
    assert claim.claim_id == "CLM-001"
    assert claim.coverage_limit == 50000.0
    assert claim.deductible == 500.0
    assert claim.claimed_amount == 12450.0
    assert claim.past_claims_count == 0


def test_policy_data_model():
    p = PolicyData(
        policy_id="POL-1001",
        policyholder_name="Sarah Chen",
        policy_type="health",
        policy_status="active",
        policy_start_date="2025-06-01",
        policy_end_date="2026-05-31",
        deductible="500.00",
        coverage_limit="50000.00",
    )
    assert p.policy_id == "POL-1001"
    assert p.coverage_limit == 50000.0


def test_claim_decision_model():
    decision = ClaimDecision(
        claim_id="CLM-001",
        policy_id="POL-1001",
        coverage_determination=CoverageDetermination(
            status="COVERED",
            reasoning="Policy active, claim type covered.",
            applicable_limit=50000.0,
            deductible=500.0,
            exclusion_triggered=None,
            covered_amount=11950.0,
        ),
        fraud_assessment=FraudAssessment(
            risk_level="LOW",
            score_breakdown={
                "duplicate_claim": FraudIndicator(flagged=False, detail="No duplicates"),
                "velocity_pattern": FraudIndicator(flagged=False, detail="First claim"),
                "amount_anomaly": FraudIndicator(flagged=False, detail="Normal range"),
                "timing_suspicious": FraudIndicator(flagged=False, detail="Mid-policy"),
                "inconsistency": FraudIndicator(flagged=False, detail="Consistent"),
                "evidence_quality": FraudIndicator(flagged=False, detail="Good docs"),
            },
            flags_count=0,
            summary="No fraud indicators.",
        ),
        routing=RoutingDecision(
            action="APPROVE",
            priority="normal",
            flags=[],
        ),
        audit_trail=AuditTrail(
            rules_applied=["policy_status", "coverage_period"],
            fraud_checks_run=["duplicate_claim", "velocity_pattern"],
            data_sources_consulted=["policy_data"],
            decision_path="Checked coverage -> all clear -> approved",
        ),
    )
    assert decision.routing.action == "APPROVE"
    assert decision.fraud_assessment.flags_count == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Write the implementation**

`app/models.py`:
```python
from pydantic import BaseModel


class ClaimSubmission(BaseModel):
    claim_id: str
    policy_id: str
    policyholder_name: str
    policyholder_email: str
    policyholder_phone: str
    policyholder_address: str
    policy_type: str
    policy_status: str
    policy_start_date: str
    policy_end_date: str
    coverage_limit: float
    deductible: float
    exclusions: str
    claim_type: str
    loss_date: str
    loss_description: str
    claimed_amount: float
    currency: str = "USD"
    claim_submission_date: str
    past_claims_count: int
    past_claims_total_amount: float
    evidence_ids: str = ""
    evidence_types: str = ""
    evidence_descriptions: str = ""


class PolicyData(BaseModel):
    policy_id: str
    policyholder_name: str
    policy_type: str
    policy_status: str
    policy_start_date: str
    policy_end_date: str
    deductible: float
    coverage_limit: float


class StructuredClaim(BaseModel):
    claim_id: str
    policy_id: str
    policyholder_name: str
    policyholder_email: str
    policy_type: str
    policy_status: str
    policy_start_date: str
    policy_end_date: str
    coverage_limit: float
    deductible: float
    exclusions: list[str]
    claim_type: str
    loss_date: str
    loss_description: str
    claimed_amount: float
    currency: str
    claim_submission_date: str
    past_claims_count: int
    past_claims_total_amount: float
    evidence_ids: list[str]
    evidence_types: list[str]
    evidence_descriptions: list[str]


class CoverageDetermination(BaseModel):
    status: str
    reasoning: str
    applicable_limit: float | None = None
    deductible: float
    exclusion_triggered: str | None = None
    covered_amount: float


class FraudIndicator(BaseModel):
    flagged: bool
    detail: str


class FraudAssessment(BaseModel):
    risk_level: str
    score_breakdown: dict[str, FraudIndicator]
    flags_count: int
    summary: str


class RoutingDecision(BaseModel):
    action: str
    priority: str
    flags: list[str]


class AuditTrail(BaseModel):
    rules_applied: list[str]
    fraud_checks_run: list[str]
    data_sources_consulted: list[str]
    decision_path: str


class ClaimDecision(BaseModel):
    claim_id: str
    policy_id: str
    coverage_determination: CoverageDetermination
    fraud_assessment: FraudAssessment
    routing: RoutingDecision
    audit_trail: AuditTrail
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py -v`
Expected: 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add app/models.py tests/test_models.py
git commit -m "feat: add Pydantic models for claims, policies, and decisions"
```

---

### Task 3: Data Layer (Policies & Claims History)

**Files:**
- Create: `app/data/__init__.py`
- Create: `app/data/policies.py`
- Create: `app/data/claims.py`
- Create: `tests/test_data.py`

- [ ] **Step 1: Write the failing test**

`tests/test_data.py`:
```python
from app.data.policies import get_policy_data, POLICIES
from app.data.claims import get_claims_history, CLAIMS


def test_get_policy_data_found():
    result = get_policy_data("POL-1001")
    assert result["policy_id"] == "POL-1001"
    assert result["policyholder_name"] == "Sarah Chen"
    assert result["policy_type"] == "health"
    assert result["policy_status"] == "active"


def test_get_policy_data_not_found():
    result = get_policy_data("POL-9999")
    assert "error" in result
    assert "not found" in result["error"].lower()


def test_get_policy_expired():
    result = get_policy_data("POL-4200")
    assert result["policy_status"] == "expired"


def test_policies_count():
    assert len(POLICIES) == 5


def test_get_claims_history_with_history():
    result = get_claims_history("POL-1001")
    assert "policy_id" in result
    assert "claims" in result
    assert isinstance(result["claims"], list)
    assert len(result["claims"]) > 0


def test_get_claims_history_no_claims():
    result = get_claims_history("POL-5678")
    assert result["claims"] == []


def test_claims_count():
    assert len(CLAIMS) == 50


def test_claim_has_required_fields():
    claim = CLAIMS[0]
    assert "claim_id" in claim
    assert "policy_id" in claim
    assert "claim_type" in claim
    assert "claimed_amount" in claim
    assert "loss_date" in claim
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Create app/data/__init__.py**

```python
```

- [ ] **Step 4: Create app/data/policies.py**

```python
POLICIES = [
    {
        "policy_id": "POL-1001",
        "policyholder_name": "Sarah Chen",
        "policy_type": "health",
        "policy_status": "active",
        "policy_start_date": "2025-06-01",
        "policy_end_date": "2026-05-31",
        "deductible": "500.00",
        "coverage_limit": "50000.00",
    },
    {
        "policy_id": "POL-2050",
        "policyholder_name": "Marcus Johnson",
        "policy_type": "auto",
        "policy_status": "active",
        "policy_start_date": "2025-03-01",
        "policy_end_date": "2026-02-28",
        "deductible": "1000.00",
        "coverage_limit": "100000.00",
    },
    {
        "policy_id": "POL-3500",
        "policyholder_name": "David Nguyen",
        "policy_type": "home",
        "policy_status": "active",
        "policy_start_date": "2025-09-01",
        "policy_end_date": "2026-08-31",
        "deductible": "2500.00",
        "coverage_limit": "350000.00",
    },
    {
        "policy_id": "POL-4200",
        "policyholder_name": "Linda Park",
        "policy_type": "auto",
        "policy_status": "expired",
        "policy_start_date": "2023-11-01",
        "policy_end_date": "2024-10-31",
        "deductible": "750.00",
        "coverage_limit": "75000.00",
    },
    {
        "policy_id": "POL-5678",
        "policyholder_name": "Robert Martinez",
        "policy_type": "health",
        "policy_status": "expired",
        "policy_start_date": "2024-01-15",
        "policy_end_date": "2025-01-14",
        "deductible": "1000.00",
        "coverage_limit": "80000.00",
    },
]


def get_policy_data(policy_id: str) -> dict:
    """Look up policy details by policy_id."""
    for policy in POLICIES:
        if policy["policy_id"] == policy_id:
            return policy
    return {"error": f"Policy {policy_id} not found"}
```

- [ ] **Step 5: Create app/data/claims.py**

This file contains all 50 test claims extracted from `workflow.py`. The data is large, so extract it directly from the existing `code_tool` function in `workflow.py` (lines 92-97 contain the JSON data as a JS string).

```python
CLAIMS = [
    {
        "claim_id": "CLM-20260403-0001",
        "policy_id": "POL-1001",
        "policyholder_name": "Sarah Chen",
        "policyholder_email": "sarah.chen@email.com",
        "policyholder_phone": "+1-415-555-0173",
        "policyholder_address": "742 Oak Street, San Francisco, CA 94102",
        "policy_type": "health",
        "policy_status": "active",
        "policy_start_date": "2025-06-01",
        "policy_end_date": "2026-05-31",
        "coverage_limit": "50000.00",
        "deductible": "500.00",
        "exclusions": "cosmetic procedures|experimental treatments",
        "claim_type": "medical",
        "loss_date": "2026-01-10",
        "loss_description": "Slipped on icy sidewalk outside grocery store. Fractured left wrist requiring emergency surgery.",
        "claimed_amount": "12450.00",
        "currency": "USD",
        "claim_submission_date": "2026-01-12",
        "past_claims_count": "0",
        "past_claims_total_amount": "0.00",
        "evidence_ids": "EV-IMG-0001|EV-DOC-0001",
        "evidence_types": "photo|document",
        "evidence_descriptions": "X-ray showing left wrist fracture|ER discharge summary from SF General Hospital",
    },
    # ... All 50 claims from workflow.py code_tool function.
    # Extract the full JSON array from workflow.py lines 92-97 (the embedded JS string)
    # and convert each object to a Python dict.
    # The implementation step must include ALL 50 claims.
]
# NOTE TO IMPLEMENTER: The full 50 claims are embedded in workflow.py inside the
# code_tool() function as a JavaScript-style JSON string starting at line 96.
# Parse that string and convert to Python dicts. Every claim must be present.


def get_claims_history(policy_id: str) -> dict:
    """Get all historical claims for a policy."""
    matching = [c for c in CLAIMS if c["policy_id"] == policy_id]
    return {
        "policy_id": policy_id,
        "total_claims": len(matching),
        "claims": matching,
    }
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/test_data.py -v`
Expected: 7 tests PASS

- [ ] **Step 7: Commit**

```bash
git add app/data/ tests/test_data.py
git commit -m "feat: add policy and claims data layer with lookup functions"
```

---

### Task 4: LangChain Tools

**Files:**
- Create: `app/tools/__init__.py`
- Create: `app/tools/policy_tools.py`
- Create: `app/tools/claims_tools.py`
- Create: `tests/test_tools.py`

- [ ] **Step 1: Write the failing test**

`tests/test_tools.py`:
```python
from app.tools.policy_tools import policy_lookup_tool
from app.tools.claims_tools import claims_history_tool


def test_policy_lookup_tool_returns_string():
    result = policy_lookup_tool.invoke({"policy_id": "POL-1001"})
    assert isinstance(result, str)
    assert "Sarah Chen" in result
    assert "health" in result


def test_policy_lookup_tool_not_found():
    result = policy_lookup_tool.invoke({"policy_id": "POL-9999"})
    assert isinstance(result, str)
    assert "not found" in result.lower()


def test_claims_history_tool_with_claims():
    result = claims_history_tool.invoke({"policy_id": "POL-1001"})
    assert isinstance(result, str)
    assert "CLM-20260403-0001" in result


def test_claims_history_tool_no_claims():
    result = claims_history_tool.invoke({"policy_id": "POL-5678"})
    assert isinstance(result, str)
    assert "0" in result or "[]" in result or "total_claims" in result


def test_policy_tool_has_name():
    assert policy_lookup_tool.name == "get_policy_data"


def test_claims_tool_has_name():
    assert claims_history_tool.name == "get_claims_history"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tools.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Create app/tools/__init__.py**

```python
```

- [ ] **Step 4: Create app/tools/policy_tools.py**

```python
import json

from langchain_core.tools import tool

from app.data.policies import get_policy_data


@tool("get_policy_data")
def policy_lookup_tool(policy_id: str) -> str:
    """Look up insurance policy details by policy ID. Returns policy type, status, coverage limits, deductible, and dates."""
    result = get_policy_data(policy_id)
    return json.dumps(result, indent=2)
```

- [ ] **Step 5: Create app/tools/claims_tools.py**

```python
import json

from langchain_core.tools import tool

from app.data.claims import get_claims_history


@tool("get_claims_history")
def claims_history_tool(policy_id: str) -> str:
    """Retrieve all historical claims for a policy ID. Returns past claim count, total amount, and individual claim details."""
    result = get_claims_history(policy_id)
    return json.dumps(result, indent=2)
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/test_tools.py -v`
Expected: 6 tests PASS

- [ ] **Step 7: Commit**

```bash
git add app/tools/ tests/test_tools.py
git commit -m "feat: add LangChain tools for policy lookup and claims history"
```

---

### Task 5: Agent 1 — Intake & Validation

**Files:**
- Create: `app/agents/__init__.py`
- Create: `app/agents/intake_agent.py`
- Create: `tests/test_intake_agent.py`

- [ ] **Step 1: Write the failing test**

`tests/test_intake_agent.py`:
```python
import json
import os
import pytest

from app.agents.intake_agent import create_intake_agent, run_intake_agent
from app.data.claims import CLAIMS


@pytest.fixture
def sample_claim():
    return CLAIMS[0]  # CLM-20260403-0001 — Sarah Chen wrist fracture


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or os.environ["ANTHROPIC_API_KEY"] == "test-key",
    reason="Requires real ANTHROPIC_API_KEY",
)
def test_intake_agent_returns_structured_json(sample_claim):
    result = run_intake_agent(sample_claim)
    assert isinstance(result, dict)
    assert result["claim_id"] == "CLM-20260403-0001"
    assert result["policy_id"] == "POL-1001"
    assert "claim_type" in result
    assert "loss_description" in result


def test_create_intake_agent_returns_runnable():
    agent = create_intake_agent()
    assert agent is not None
    assert hasattr(agent, "invoke")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_intake_agent.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Create app/agents/__init__.py**

```python
```

- [ ] **Step 4: Create app/agents/intake_agent.py**

```python
import json

from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

from app.config import settings
from app.tools.policy_tools import policy_lookup_tool
from app.tools.claims_tools import claims_history_tool

INTAKE_SYSTEM_PROMPT = """You are Agent 1: Intake & Validation Agent in an insurance claims processing pipeline.

## YOUR ROLE

You receive raw claim submissions, validate policy status and coverage eligibility, and output a structured claim record.

## PROCESSING STEPS

1. Receive the claim submission data
2. Use the get_policy_data tool to look up the policy details by policy_id
3. Use the get_claims_history tool to retrieve past claims for this policy
4. Validate: policy is active on the loss_date
5. Validate: loss falls within coverage period (policy_start_date to policy_end_date)
6. Validate: claim_type is appropriate for the policy_type
7. Check if any exclusions apply to this claim
8. Normalize all fields into the structured output format

## OUTPUT FORMAT

You MUST respond with ONLY valid JSON. No markdown, no backticks, no explanation.

Return a JSON object with these fields:
{
  "claim_id": "<from input>",
  "policy_id": "<from input>",
  "policyholder_name": "<from input>",
  "policyholder_email": "<from input>",
  "policy_type": "<from policy lookup>",
  "policy_status": "<from policy lookup>",
  "policy_start_date": "<from policy lookup>",
  "policy_end_date": "<from policy lookup>",
  "coverage_limit": <number from policy lookup>,
  "deductible": <number from policy lookup>,
  "exclusions": ["<split from pipe-separated string>"],
  "claim_type": "<from input>",
  "loss_date": "<from input>",
  "loss_description": "<from input>",
  "claimed_amount": <number from input>,
  "currency": "<from input>",
  "claim_submission_date": "<from input>",
  "past_claims_count": <number from claims history>,
  "past_claims_total_amount": <number from claims history>,
  "evidence_ids": ["<split from pipe-separated string>"],
  "evidence_types": ["<split from pipe-separated string>"],
  "evidence_descriptions": ["<split from pipe-separated string>"]
}

## RULES
- ALWAYS use both tools before producing output
- Output ONLY the JSON object — no commentary
- All numeric fields must be numbers, not strings
- Split pipe-separated fields (exclusions, evidence_*) into arrays
"""


def create_intake_agent():
    """Create the intake & validation agent."""
    llm = ChatAnthropic(
        model=settings.model_name,
        api_key=settings.anthropic_api_key,
        temperature=0,
        max_tokens=4096,
    )
    tools = [policy_lookup_tool, claims_history_tool]
    return create_react_agent(llm, tools, prompt=INTAKE_SYSTEM_PROMPT)


def run_intake_agent(claim_data: dict) -> dict:
    """Run the intake agent on a claim submission and return structured output."""
    agent = create_intake_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": json.dumps(claim_data)}]}
    )
    last_message = result["messages"][-1]
    content = last_message.content if hasattr(last_message, "content") else str(last_message)

    # Parse JSON from response (handle potential markdown wrapping)
    text = content.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1])
    return json.loads(text)
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_intake_agent.py -v`

Expected:
- `test_create_intake_agent_returns_runnable` — PASS
- `test_intake_agent_returns_structured_json` — SKIP (unless ANTHROPIC_API_KEY is set)

- [ ] **Step 6: Commit**

```bash
git add app/agents/ tests/test_intake_agent.py
git commit -m "feat: add Agent 1 (Intake & Validation) with LangChain ReAct agent"
```

---

### Task 6: Agent 2 — Coverage & Fraud Detection

**Files:**
- Create: `app/agents/fraud_agent.py`
- Create: `tests/test_fraud_agent.py`

- [ ] **Step 1: Write the failing test**

`tests/test_fraud_agent.py`:
```python
import json
import os
import pytest

from app.agents.fraud_agent import create_fraud_agent, run_fraud_agent


@pytest.fixture
def structured_claim_approve():
    """A clean claim that should be approved — first claim, low amount, active policy."""
    return {
        "claim_id": "CLM-20260403-0001",
        "policy_id": "POL-1001",
        "policyholder_name": "Sarah Chen",
        "policyholder_email": "sarah.chen@email.com",
        "policy_type": "health",
        "policy_status": "active",
        "policy_start_date": "2025-06-01",
        "policy_end_date": "2026-05-31",
        "coverage_limit": 50000.0,
        "deductible": 500.0,
        "exclusions": ["cosmetic procedures", "experimental treatments"],
        "claim_type": "medical",
        "loss_date": "2026-01-10",
        "loss_description": "Slipped on icy sidewalk. Fractured left wrist requiring emergency surgery.",
        "claimed_amount": 12450.0,
        "currency": "USD",
        "claim_submission_date": "2026-01-12",
        "past_claims_count": 0,
        "past_claims_total_amount": 0.0,
        "evidence_ids": ["EV-IMG-0001", "EV-DOC-0001"],
        "evidence_types": ["photo", "document"],
        "evidence_descriptions": ["X-ray showing fracture", "ER discharge summary"],
    }


@pytest.fixture
def structured_claim_deny():
    """A lapsed-policy claim that should be denied."""
    return {
        "claim_id": "CLM-20260403-0023",
        "policy_id": "POL-2050",
        "policyholder_name": "Marcus Johnson",
        "policyholder_email": "m.johnson@corporate.net",
        "policy_type": "auto",
        "policy_status": "lapsed",
        "policy_start_date": "2025-03-01",
        "policy_end_date": "2026-02-28",
        "coverage_limit": 100000.0,
        "deductible": 1000.0,
        "exclusions": ["racing", "intentional damage", "driving under influence"],
        "claim_type": "collision",
        "loss_date": "2026-03-15",
        "loss_description": "Fender bender in parking lot.",
        "claimed_amount": 2200.0,
        "currency": "USD",
        "claim_submission_date": "2026-03-16",
        "past_claims_count": 7,
        "past_claims_total_amount": 97500.0,
        "evidence_ids": ["EV-IMG-0020"],
        "evidence_types": ["photo"],
        "evidence_descriptions": ["Scraped quarter panel"],
    }


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or os.environ["ANTHROPIC_API_KEY"] == "test-key",
    reason="Requires real ANTHROPIC_API_KEY",
)
def test_fraud_agent_approves_clean_claim(structured_claim_approve):
    result = run_fraud_agent(structured_claim_approve)
    assert isinstance(result, dict)
    assert result["claim_id"] == "CLM-20260403-0001"
    assert result["coverage_determination"]["status"] == "COVERED"
    assert result["fraud_assessment"]["risk_level"] == "LOW"
    assert result["routing"]["action"] in ("APPROVE", "APPROVE_FOR_PROCESSING")


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or os.environ["ANTHROPIC_API_KEY"] == "test-key",
    reason="Requires real ANTHROPIC_API_KEY",
)
def test_fraud_agent_denies_lapsed_policy(structured_claim_deny):
    result = run_fraud_agent(structured_claim_deny)
    assert isinstance(result, dict)
    assert result["coverage_determination"]["status"] == "NOT_COVERED"
    assert result["routing"]["action"] == "DENY"


def test_create_fraud_agent_returns_runnable():
    agent = create_fraud_agent()
    assert agent is not None
    assert hasattr(agent, "invoke")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_fraud_agent.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Create app/agents/fraud_agent.py**

```python
import json

from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

from app.config import settings

FRAUD_SYSTEM_PROMPT = """You are the Coverage & Fraud Detection Agent (Agent 2) in an insurance claims processing pipeline. You receive structured claim records from the Intake Agent and produce coverage determinations with fraud risk assessments.

## YOUR ROLE

You are a senior insurance claims analyst specializing in coverage verification and fraud detection. You are methodical, conservative on fraud (better to flag than miss), and always explain your reasoning.

## INPUT FORMAT

You receive a structured claim record with these fields:
- claim_id, policy_id, policyholder_name, policyholder_email
- policy_type, policy_status
- policy_start_date, policy_end_date
- coverage_limit, deductible, exclusions
- claim_type, loss_date, loss_description
- claimed_amount, currency
- claim_submission_date
- past_claims_count, past_claims_total_amount
- evidence_ids, evidence_types, evidence_descriptions

## TASK 1: COVERAGE VALIDATION

Check ALL of the following:

1. **Policy Status**: Is the policy active on the loss_date? If expired, suspended, lapsed, or cancelled -> NOT_COVERED.
2. **Coverage Period**: Did the loss occur within policy_start_date and policy_end_date? If not -> NOT_COVERED.
3. **Claim Type vs. Policy Type**: Is this claim type covered under this policy type? (e.g., medical under health = yes; medical under auto = no)
4. **Exclusions Check**: Is the claim type or cause of loss listed in the exclusions? If yes -> NOT_COVERED.
5. **Coverage Limits**: Is the claimed_amount within coverage_limit? If over -> PARTIALLY_COVERED.
6. **Deductible**: Note the applicable deductible.

Output: COVERED | PARTIALLY_COVERED | NOT_COVERED

## TASK 2: FRAUD RISK ASSESSMENT (6-Point Check)

1. **Duplicate Claim**: Same loss type, similar amount (within 20%), within 90 days? -> flag
2. **Velocity Pattern**: 3+ claims in past 12 months? 5+ total? -> flag
3. **Amount Anomaly**: >3x average for claim type? Suspiciously round number? -> flag
4. **Timing Suspicious**: Within 30 days of policy start or end? -> flag
5. **Inconsistency**: Description conflicts with claim type, amount, or evidence? -> flag
6. **Evidence Quality**: High-value claim with minimal documentation? -> flag

Scoring:
- LOW: 0-1 flags, no strong signals
- MEDIUM: 2-3 flags, or 1 strong signal
- HIGH: 4+ flags, or duplicate + amount anomaly + timing

## TASK 3: ROUTING DECISION

| Coverage | Fraud Risk | Action |
|----------|-----------|--------|
| COVERED | LOW | APPROVE |
| COVERED | MEDIUM | FLAG_FOR_REVIEW |
| COVERED | HIGH | ESCALATE_TO_HUMAN |
| PARTIALLY_COVERED | LOW | FLAG_FOR_REVIEW |
| PARTIALLY_COVERED | MEDIUM/HIGH | ESCALATE_TO_HUMAN |
| NOT_COVERED | Any | DENY |

## OUTPUT FORMAT

Respond with ONLY valid JSON:

{
  "claim_id": "<from input>",
  "policy_id": "<from input>",
  "timestamp": "<current ISO 8601>",
  "coverage_determination": {
    "status": "COVERED | PARTIALLY_COVERED | NOT_COVERED",
    "reasoning": "<step-by-step explanation>",
    "applicable_limit": <number or null>,
    "deductible": <number>,
    "exclusion_triggered": "<name or null>",
    "covered_amount": <number after deductible and limits>
  },
  "fraud_assessment": {
    "risk_level": "LOW | MEDIUM | HIGH",
    "score_breakdown": {
      "duplicate_claim": {"flagged": true/false, "detail": "<explanation>"},
      "velocity_pattern": {"flagged": true/false, "detail": "<explanation>"},
      "amount_anomaly": {"flagged": true/false, "detail": "<explanation>"},
      "timing_suspicious": {"flagged": true/false, "detail": "<explanation>"},
      "inconsistency": {"flagged": true/false, "detail": "<explanation>"},
      "evidence_quality": {"flagged": true/false, "detail": "<explanation>"}
    },
    "flags_count": <number>,
    "summary": "<1-2 sentence summary>"
  },
  "routing": {
    "action": "APPROVE | FLAG_FOR_REVIEW | ESCALATE_TO_HUMAN | DENY",
    "priority": "normal | elevated | urgent",
    "flags": ["<specific concerns>"]
  },
  "audit_trail": {
    "rules_applied": ["<coverage rules checked>"],
    "fraud_checks_run": ["<fraud indicators evaluated>"],
    "data_sources_consulted": ["<sources used>"],
    "decision_path": "<narrative: checked X -> found Y -> determined Z>"
  }
}

## RULES
- NEVER approve without checking ALL coverage rules first
- NEVER assign LOW fraud without evaluating ALL 6 indicators
- When in doubt on fraud, score UP not down
- Every field must be populated
- Output ONLY the JSON object
"""


def create_fraud_agent():
    """Create the coverage & fraud detection agent."""
    llm = ChatAnthropic(
        model=settings.model_name,
        api_key=settings.anthropic_api_key,
        temperature=0,
        max_tokens=4096,
    )
    return create_react_agent(llm, tools=[], prompt=FRAUD_SYSTEM_PROMPT)


def run_fraud_agent(structured_claim: dict) -> dict:
    """Run the fraud detection agent on a structured claim."""
    agent = create_fraud_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": json.dumps(structured_claim)}]}
    )
    last_message = result["messages"][-1]
    content = last_message.content if hasattr(last_message, "content") else str(last_message)

    text = content.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1])
    return json.loads(text)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_fraud_agent.py -v`

Expected:
- `test_create_fraud_agent_returns_runnable` — PASS
- LLM-dependent tests — SKIP (unless ANTHROPIC_API_KEY is set)

- [ ] **Step 5: Commit**

```bash
git add app/agents/fraud_agent.py tests/test_fraud_agent.py
git commit -m "feat: add Agent 2 (Coverage & Fraud Detection) with 6-point fraud rubric"
```

---

### Task 7: LangGraph Pipeline (Agent 1 → Agent 2)

**Files:**
- Create: `app/pipeline.py`
- Create: `tests/test_pipeline.py`

- [ ] **Step 1: Write the failing test**

`tests/test_pipeline.py`:
```python
import os
import pytest

from app.pipeline import create_pipeline, run_pipeline
from app.data.claims import CLAIMS


@pytest.fixture
def clean_claim():
    return CLAIMS[0]  # CLM-20260403-0001 — straightforward approval


@pytest.fixture
def lapsed_claim():
    """CLM-20260403-0023 — Marcus Johnson, policy lapsed, loss after expiry."""
    return CLAIMS[22]


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or os.environ["ANTHROPIC_API_KEY"] == "test-key",
    reason="Requires real ANTHROPIC_API_KEY",
)
def test_pipeline_end_to_end_approve(clean_claim):
    result = run_pipeline(clean_claim)
    assert "claim_id" in result
    assert "coverage_determination" in result
    assert "fraud_assessment" in result
    assert "routing" in result
    assert result["routing"]["action"] in ("APPROVE", "APPROVE_FOR_PROCESSING")


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or os.environ["ANTHROPIC_API_KEY"] == "test-key",
    reason="Requires real ANTHROPIC_API_KEY",
)
def test_pipeline_end_to_end_deny(lapsed_claim):
    result = run_pipeline(lapsed_claim)
    assert result["coverage_determination"]["status"] == "NOT_COVERED"
    assert result["routing"]["action"] == "DENY"


def test_create_pipeline_returns_runnable():
    pipeline = create_pipeline()
    assert pipeline is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Create app/pipeline.py**

```python
import json
import logging
from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END

from app.agents.intake_agent import run_intake_agent
from app.agents.fraud_agent import run_fraud_agent

logger = logging.getLogger(__name__)


class PipelineState(TypedDict):
    claim_input: dict
    structured_claim: dict
    decision: dict


def intake_node(state: PipelineState) -> dict:
    """Run Agent 1: Intake & Validation."""
    logger.info("Running intake agent for claim %s", state["claim_input"].get("claim_id"))
    structured = run_intake_agent(state["claim_input"])
    return {"structured_claim": structured}


def fraud_node(state: PipelineState) -> dict:
    """Run Agent 2: Coverage & Fraud Detection."""
    logger.info("Running fraud agent for claim %s", state["structured_claim"].get("claim_id"))
    decision = run_fraud_agent(state["structured_claim"])
    return {"decision": decision}


def create_pipeline():
    """Create the LangGraph pipeline: Intake -> Fraud Detection."""
    graph = StateGraph(PipelineState)
    graph.add_node("intake", intake_node)
    graph.add_node("fraud_detection", fraud_node)
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "fraud_detection")
    graph.add_edge("fraud_detection", END)
    return graph.compile()


def run_pipeline(claim_data: dict) -> dict:
    """Run a claim through the full pipeline and return the decision."""
    pipeline = create_pipeline()
    result = pipeline.invoke({
        "claim_input": claim_data,
        "structured_claim": {},
        "decision": {},
    })
    return result["decision"]
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pipeline.py -v`

Expected:
- `test_create_pipeline_returns_runnable` — PASS
- LLM-dependent tests — SKIP (unless ANTHROPIC_API_KEY is set)

- [ ] **Step 5: Commit**

```bash
git add app/pipeline.py tests/test_pipeline.py
git commit -m "feat: add LangGraph pipeline chaining intake -> fraud detection"
```

---

### Task 8: FastAPI Endpoint

**Files:**
- Create: `app/main.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: Write the failing test**

`tests/test_api.py`:
```python
import os
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_process_claim_validation_error(client):
    response = client.post("/claims/process", json={"bad": "data"})
    assert response.status_code == 422


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or os.environ["ANTHROPIC_API_KEY"] == "test-key",
    reason="Requires real ANTHROPIC_API_KEY",
)
def test_process_claim_end_to_end(client):
    claim = {
        "claim_id": "CLM-20260403-0001",
        "policy_id": "POL-1001",
        "policyholder_name": "Sarah Chen",
        "policyholder_email": "sarah.chen@email.com",
        "policyholder_phone": "+1-415-555-0173",
        "policyholder_address": "742 Oak Street, San Francisco, CA 94102",
        "policy_type": "health",
        "policy_status": "active",
        "policy_start_date": "2025-06-01",
        "policy_end_date": "2026-05-31",
        "coverage_limit": "50000.00",
        "deductible": "500.00",
        "exclusions": "cosmetic procedures|experimental treatments",
        "claim_type": "medical",
        "loss_date": "2026-01-10",
        "loss_description": "Slipped on icy sidewalk. Fractured left wrist.",
        "claimed_amount": "12450.00",
        "currency": "USD",
        "claim_submission_date": "2026-01-12",
        "past_claims_count": "0",
        "past_claims_total_amount": "0.00",
        "evidence_ids": "EV-IMG-0001|EV-DOC-0001",
        "evidence_types": "photo|document",
        "evidence_descriptions": "X-ray|ER summary",
    }
    response = client.post("/claims/process", json=claim)
    assert response.status_code == 200
    data = response.json()
    assert "claim_id" in data
    assert "routing" in data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Create app/main.py**

```python
import logging

from fastapi import FastAPI, HTTPException

from app.models import ClaimSubmission
from app.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="ClaimSnap", description="AI-powered insurance claims processing")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/claims/process")
def process_claim(claim: ClaimSubmission):
    try:
        logger.info("Processing claim %s", claim.claim_id)
        result = run_pipeline(claim.model_dump())
        return result
    except Exception as e:
        logger.exception("Error processing claim %s", claim.claim_id)
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_api.py -v`

Expected:
- `test_health_check` — PASS
- `test_process_claim_validation_error` — PASS
- `test_process_claim_end_to_end` — SKIP (unless ANTHROPIC_API_KEY set)

- [ ] **Step 5: Commit**

```bash
git add app/main.py tests/test_api.py
git commit -m "feat: add FastAPI endpoint for claims processing"
```

---

### Task 9: End-to-End Integration Test

**Files:**
- Create: `tests/test_integration.py`

This task runs a selection of claims through the full pipeline to validate the decision matrix works end-to-end.

- [ ] **Step 1: Write the integration test**

`tests/test_integration.py`:
```python
import os
import pytest

from app.pipeline import run_pipeline
from app.data.claims import CLAIMS


pytestmark = pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY") or os.environ["ANTHROPIC_API_KEY"] == "test-key",
    reason="Requires real ANTHROPIC_API_KEY",
)


def _find_claim(claim_id: str) -> dict:
    for c in CLAIMS:
        if c["claim_id"] == claim_id:
            return c
    raise ValueError(f"Claim {claim_id} not found in test data")


class TestApprovalCases:
    """Claims that should be approved: active policy, low fraud, within limits."""

    def test_sarah_first_claim_wrist_fracture(self):
        result = run_pipeline(_find_claim("CLM-20260403-0001"))
        assert result["coverage_determination"]["status"] == "COVERED"
        assert result["fraud_assessment"]["risk_level"] == "LOW"
        assert result["routing"]["action"] in ("APPROVE", "APPROVE_FOR_PROCESSING")

    def test_marcus_first_collision(self):
        result = run_pipeline(_find_claim("CLM-20260403-0008"))
        assert result["coverage_determination"]["status"] == "COVERED"
        assert result["routing"]["action"] in ("APPROVE", "APPROVE_FOR_PROCESSING")

    def test_david_kitchen_fire(self):
        result = run_pipeline(_find_claim("CLM-20260403-0015"))
        assert result["coverage_determination"]["status"] == "COVERED"
        assert result["routing"]["action"] in ("APPROVE", "APPROVE_FOR_PROCESSING")


class TestDenialCases:
    """Claims that should be denied: lapsed policy, loss outside coverage period."""

    def test_marcus_lapsed_policy(self):
        result = run_pipeline(_find_claim("CLM-20260403-0023"))
        assert result["coverage_determination"]["status"] == "NOT_COVERED"
        assert result["routing"]["action"] == "DENY"


class TestEscalationCases:
    """Claims that should be escalated or flagged: high fraud indicators."""

    def test_marcus_theft_near_expiry(self):
        """Vehicle theft 29 days before policy expiry with 4 prior claims."""
        result = run_pipeline(_find_claim("CLM-20260403-0012"))
        assert result["fraud_assessment"]["risk_level"] in ("MEDIUM", "HIGH")
        assert result["routing"]["action"] in ("FLAG_FOR_REVIEW", "ESCALATE_TO_HUMAN")

    def test_sarah_high_frequency(self):
        """Fifth claim in 10 months — velocity pattern should flag."""
        result = run_pipeline(_find_claim("CLM-20260403-0005"))
        assert result["fraud_assessment"]["risk_level"] in ("MEDIUM", "HIGH")
        assert result["routing"]["action"] in ("FLAG_FOR_REVIEW", "ESCALATE_TO_HUMAN")
```

- [ ] **Step 2: Run the integration tests (requires API key)**

Run: `pytest tests/test_integration.py -v --timeout=120`

Expected: All tests PASS (each takes 10-30s due to LLM calls)

- [ ] **Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add end-to-end integration tests for approval, denial, and escalation"
```

---

### Task 10: Cleanup & Manual Test

**Files:**
- Delete: `config.py` (old n8ntocode config)
- Modify: `.gitignore` (add `*.swp`)

- [ ] **Step 1: Remove old files**

The old `config.py`, `workflow.py`, `n8ntocode.json`, `AGENTS.md`, and `README.md` are from the n8ntocode generation. Keep `workflow.py` and `n8ntocode.json` as reference but remove the old `config.py` since it conflicts with `app/config.py`.

```bash
git rm config.py
```

- [ ] **Step 2: Add .swp to gitignore**

Add `*.swp` to `.gitignore` (there's a `.requirements.txt.swp` in the repo).

- [ ] **Step 3: Start the server manually**

Run:
```bash
uvicorn app.main:app --reload --port 8000
```

Expected: Server starts on `http://localhost:8000`

- [ ] **Step 4: Test with curl**

```bash
curl -X POST http://localhost:8000/claims/process \
  -H "Content-Type: application/json" \
  -d '{
    "claim_id": "CLM-20260403-0001",
    "policy_id": "POL-1001",
    "policyholder_name": "Sarah Chen",
    "policyholder_email": "sarah.chen@email.com",
    "policyholder_phone": "+1-415-555-0173",
    "policyholder_address": "742 Oak Street, San Francisco, CA 94102",
    "policy_type": "health",
    "policy_status": "active",
    "policy_start_date": "2025-06-01",
    "policy_end_date": "2026-05-31",
    "coverage_limit": "50000.00",
    "deductible": "500.00",
    "exclusions": "cosmetic procedures|experimental treatments",
    "claim_type": "medical",
    "loss_date": "2026-01-10",
    "loss_description": "Slipped on icy sidewalk. Fractured left wrist requiring emergency surgery.",
    "claimed_amount": "12450.00",
    "currency": "USD",
    "claim_submission_date": "2026-01-12",
    "past_claims_count": "0",
    "past_claims_total_amount": "0.00",
    "evidence_ids": "EV-IMG-0001|EV-DOC-0001",
    "evidence_types": "photo|document",
    "evidence_descriptions": "X-ray showing left wrist fracture|ER discharge summary"
  }'
```

Expected: JSON response with `routing.action` = `"APPROVE"`, `coverage_determination.status` = `"COVERED"`, `fraud_assessment.risk_level` = `"LOW"`

- [ ] **Step 5: Test a denial case**

```bash
curl -X POST http://localhost:8000/claims/process \
  -H "Content-Type: application/json" \
  -d '{
    "claim_id": "CLM-20260403-0023",
    "policy_id": "POL-2050",
    "policyholder_name": "Marcus Johnson",
    "policyholder_email": "m.johnson@corporate.net",
    "policyholder_phone": "+1-212-555-0891",
    "policyholder_address": "15 West 34th St Apt 12B, New York, NY 10001",
    "policy_type": "auto",
    "policy_status": "lapsed",
    "policy_start_date": "2025-03-01",
    "policy_end_date": "2026-02-28",
    "coverage_limit": "100000.00",
    "deductible": "1000.00",
    "exclusions": "racing|intentional damage|driving under influence",
    "claim_type": "collision",
    "loss_date": "2026-03-15",
    "loss_description": "Fender bender in parking lot. Scraped right rear quarter panel.",
    "claimed_amount": "2200.00",
    "currency": "USD",
    "claim_submission_date": "2026-03-16",
    "past_claims_count": "7",
    "past_claims_total_amount": "97500.00",
    "evidence_ids": "EV-IMG-0020",
    "evidence_types": "photo",
    "evidence_descriptions": "Scraped quarter panel with concrete dust"
  }'
```

Expected: JSON response with `routing.action` = `"DENY"`, `coverage_determination.status` = `"NOT_COVERED"`

- [ ] **Step 6: Commit cleanup**

```bash
git rm config.py
git add .gitignore
git commit -m "chore: remove old n8ntocode config, add swp to gitignore"
```
