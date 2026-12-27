import ast
import os
import re
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

app = FastAPI(
    title="HireAI — Autonomous Voice & Code Technical Interviewer",
    version="1.0.0",
    description="Interactive AI Mock Interviewer simulating FAANG/Senior Engineering interviews with real-time static rubric feedback.",
)

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
_raw_origins = os.environ.get("ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in _raw_origins.split(",")
    if origin.strip() and origin.strip() != "*"
] or DEFAULT_ALLOWED_ORIGINS

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Supported Roles & Problem Bank
INTERVIEW_BANK = {
    "fullstack": [
        {
            "id": 1,
            "title": "Design a Distributed Rate Limiter (Token Bucket)",
            "difficulty": "Medium",
            "category": "System Design & Node.js",
            "prompt": "Explain how you would design an API rate limiter supporting 10,000 req/sec across multiple server instances using Redis. Write the token bucket algorithm in TypeScript/Python.",
            "starterCode": "function isRateLimited(userId: string, limit: number, windowSec: number): boolean {\n  // TODO: Implement sliding window or token bucket\n  return false;\n}"
        },
        {
            "id": 2,
            "title": "Two Sum & Optimization with Hash Map",
            "difficulty": "Easy-Medium",
            "category": "Algorithms",
            "prompt": "Given an array of integers nums and an integer target, return indices of the two numbers such that they add up to target in O(N) time complexity.",
            "starterCode": "def two_sum(nums: list[int], target: int) -> list[int]:\n    # Implement O(N) solution using dict\n    pass"
        }
    ],
    "backend": [
        {
            "id": 3,
            "title": "PostgreSQL Concurrency & Row Locking (Deadlock Prevention)",
            "difficulty": "Hard",
            "category": "Database Engineering",
            "prompt": "You are handling concurrent financial transfers between two accounts. How do you prevent deadlocks when Account A transfers to B while B transfers to A simultaneously?",
            "starterCode": "async def transfer_funds(from_id: int, to_id: int, amount: float):\n    # Acquire locks in deterministic order\n    pass"
        }
    ],
    "ai_engineer": [
        {
            "id": 4,
            "title": "Implement RAG Chunking with Cosine Similarity",
            "difficulty": "Medium-Hard",
            "category": "AI / NLP",
            "prompt": "Write a vector search query function that computes cosine similarity between query embeddings and a set of document chunks in pure Python/NumPy.",
            "starterCode": "import numpy as np\n\ndef cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:\n    # Return cosine similarity\n    return 0.0"
        }
    ]
}

class EvaluateRequest(BaseModel):
    role: str = Field(..., min_length=1, max_length=64)
    problemId: int = Field(..., ge=1)
    userCode: str = Field(..., min_length=1, max_length=20000)
    spokenExplanation: Optional[str] = Field(default="", max_length=5000)

    @field_validator("role", "userCode")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank.")
        return value


class Scorecard(BaseModel):
    overallScore: int
    algorithmScore: int
    codeQualityScore: int
    communicationScore: int
    timeComplexity: str
    spaceComplexity: str
    strengths: List[str]
    areasToImprove: List[str]
    verdict: str
    evaluationMode: str = "static_rubric_mock"
    disclaimer: str = "Static AST/heuristic rubric only — code is NOT executed and no live LLM is connected."


_COMM_KEYWORDS = (
    "complexity", "o(n", "o(1", "hash", "map", "dict", "set", "loop",
    "lock", "deadlock", "order", "transaction", "redis", "token", "bucket",
    "window", "rate", "cosine", "norm", "dot", "vector", "edge", "space",
    "time", "trade", "memory",
)


def _score_communication(explanation: str) -> tuple[int, List[str], List[str]]:
    cleaned = (explanation or "").strip()
    if not cleaned:
        return (
            25,
            [],
            ["Provide a verbal explanation describing your approach and complexity trade-offs."],
        )
    words = cleaned.split()
    lower = cleaned.lower()
    hits = sum(1 for kw in _COMM_KEYWORDS if kw in lower)
    if len(words) < 5:
        return (
            45,
            [],
            ["Expand your explanation with concrete time/space complexity reasoning."],
        )
    score = min(95, 60 + min(20, len(words)) + min(15, hits * 4))
    strengths = ["Provided verbal reasoning alongside code."] if score >= 70 else []
    improve = [] if hits >= 2 else ["Explicitly mention time/space complexity and edge cases."]
    return score, strengths, improve


def _has_nested_loop(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            for child in ast.walk(node):
                if child is not node and isinstance(child, (ast.For, ast.AsyncFor, ast.While)):
                    return True
    return False


def _is_stub_body(stmts: List[ast.stmt]) -> bool:
    meaningful = []
    for stmt in stmts:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue  # docstring or Ellipsis
        meaningful.append(stmt)
    if not meaningful:
        return True
    if len(meaningful) == 1 and isinstance(meaningful[0], ast.Return):
        val = meaningful[0].value
        if val is None or isinstance(val, ast.Constant) or (isinstance(val, ast.List) and not val.elts):
            return True
    return False


def _evaluate_ts_rate_limiter(code: str, comm_score: int, comm_strengths: List[str], comm_improve: List[str]) -> Scorecard:
    code_lines = [
        line.strip()
        for line in code.splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]
    lower = code.lower()
    has_func = bool(re.search(r"\b(function\s+\w+|const\s+\w+\s*=\s*\(|=>)", code))
    has_todo = "todo" in lower
    domain_terms = ("token", "bucket", "window", "timestamp", "refill", "redis", "limit", "capacity", "now()")
    domain_hits = sum(1 for term in domain_terms if term in lower)
    has_guard = bool(re.search(r"\b(if\s*\(|throw\s+)", code))
    has_state_store = bool(re.search(r"\b(new\s+Map|Map<|redis|Record<)", code))
    balanced_braces = code.count("{") == code.count("}") and code.count("{") >= 1
    non_stub = len(code_lines) >= 4 and not re.search(r"^\s*return\s+false\s*;?\s*$", "\n".join(code_lines), re.MULTILINE)

    strengths = list(comm_strengths)
    improve = list(comm_improve)

    if not has_func or not balanced_braces or len(code_lines) < 3:
        improve.insert(0, "Submit a complete, syntactically balanced function implementation.")
        overall = max(10, min(30, int(15 * 0.45 + 15 * 0.30 + comm_score * 0.25)))
        return Scorecard(
            overallScore=overall,
            algorithmScore=15,
            codeQualityScore=15,
            communicationScore=comm_score,
            timeComplexity="Unknown (Incomplete or malformed)",
            spaceComplexity="Unknown",
            strengths=strengths,
            areasToImprove=improve,
            verdict="Needs Improvement / Did Not Pass",
        )

    algo = 30
    if domain_hits >= 2:
        algo += 25
        strengths.append("References rate-limiting state/time concepts (tokens, window, or refill).")
    else:
        improve.append("Implement concrete token-bucket or sliding-window tracking logic.")
    if has_state_store:
        algo += 20
        strengths.append("Uses an explicit state store (Map/Redis) for per-client counters.")
    else:
        improve.append("Store per-user state in a Map or shared Redis store.")
    if non_stub and not has_todo:
        algo += 15
    else:
        improve.append("Replace TODO/placeholder logic with a complete decision path.")

    quality = 45 + (20 if balanced_braces else 0) + (15 if has_guard else 0) + (10 if len(code_lines) >= 5 else 0)
    if not has_guard:
        improve.append("Add boundary checks for invalid limits or empty window states.")
    if has_todo:
        quality = max(30, quality - 15)

    algo = min(95, algo)
    quality = min(95, quality)
    overall = round(algo * 0.45 + quality * 0.30 + comm_score * 0.25)
    verdict = (
        "Strong Hire (Static Rubric — Not Executed)" if overall >= 85
        else "Hire (Static Rubric — Not Executed)" if overall >= 70
        else "Borderline (Static Rubric — Not Executed)" if overall >= 50
        else "Needs Improvement / Did Not Pass"
    )
    return Scorecard(
        overallScore=overall,
        algorithmScore=algo,
        codeQualityScore=quality,
        communicationScore=comm_score,
        timeComplexity="O(1) per request (estimated — not executed)" if has_state_store else "Unknown (not executed)",
        spaceComplexity="O(U) active users (estimated)" if has_state_store else "Unknown",
        strengths=strengths,
        areasToImprove=improve,
        verdict=verdict,
    )


def _evaluate_python_ast(
    code: str,
    problem_id: int,
    comm_score: int,
    comm_strengths: List[str],
    comm_improve: List[str],
) -> Scorecard:
    strengths = list(comm_strengths)
    improve = list(comm_improve)

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        improve.insert(0, f"Fix Python syntax error at line {exc.lineno or '?'}: {exc.msg}.")
        overall = round(10 * 0.45 + 15 * 0.30 + comm_score * 0.25)
        return Scorecard(
            overallScore=overall,
            algorithmScore=10,
            codeQualityScore=15,
            communicationScore=comm_score,
            timeComplexity="Unknown (Syntax error)",
            spaceComplexity="Unknown",
            strengths=strengths,
            areasToImprove=improve,
            verdict="Syntax Error / Did Not Pass",
        )

    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not funcs:
        improve.insert(0, "Define a function implementing the requested solution.")
        overall = round(15 * 0.45 + 20 * 0.30 + comm_score * 0.25)
        return Scorecard(
            overallScore=overall,
            algorithmScore=15,
            codeQualityScore=20,
            communicationScore=comm_score,
            timeComplexity="Unknown (No function defined)",
            spaceComplexity="Unknown",
            strengths=strengths,
            areasToImprove=improve,
            verdict="Needs Improvement / Did Not Pass",
        )

    primary = funcs[0]
    if _is_stub_body(primary.body):
        improve.insert(0, "Replace the placeholder/stub function body with working logic.")
        overall = round(20 * 0.45 + 30 * 0.30 + comm_score * 0.25)
        return Scorecard(
            overallScore=overall,
            algorithmScore=20,
            codeQualityScore=30,
            communicationScore=comm_score,
            timeComplexity="Unknown (Stub implementation)",
            spaceComplexity="Unknown",
            strengths=strengths,
            areasToImprove=improve,
            verdict="Needs Improvement / Did Not Pass",
        )

    has_loop = any(isinstance(n, (ast.For, ast.AsyncFor, ast.While)) for n in ast.walk(tree))
    nested_loop = _has_nested_loop(tree)
    has_hash_map = any(
        isinstance(n, (ast.Dict, ast.Set, ast.DictComp, ast.SetComp))
        or (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"dict", "set", "defaultdict", "Counter"})
        for n in ast.walk(tree)
    )
    has_membership = any(isinstance(op, (ast.In, ast.NotIn)) for n in ast.walk(tree) if isinstance(n, ast.Compare) for op in n.ops)
    has_sub_or_add = any(isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Sub, ast.Add)) for n in ast.walk(tree))
    has_guard = any(isinstance(n, (ast.If, ast.Try, ast.Raise)) for n in ast.walk(tree))
    has_return_value = any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(primary))
    has_annotations = bool(primary.returns or any(a.annotation is not None for a in primary.args.args))
    stmt_count = sum(1 for _ in ast.walk(primary) if isinstance(_, ast.stmt))
    lower = code.lower()
    calls = {
        (n.func.id if isinstance(n.func, ast.Name) else n.func.attr)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))
    }

    time_est = "Unknown (not executed)"
    space_est = "O(1) (estimated)"
    algo = 40

    if problem_id == 2:  # Two Sum
        arg_count = len(primary.args.args)
        if arg_count >= 2:
            algo += 10
        else:
            improve.append("Accept both `nums` and `target` parameters.")
        if has_loop:
            algo += 10
        if has_hash_map and not nested_loop:
            algo += 20
            strengths.append("Uses a hash map/set structure without nested loops (AST check).")
            time_est = "O(N) (estimated — not executed)"
            space_est = "O(N) auxiliary (estimated)"
        elif nested_loop:
            time_est = "O(N^2) (nested loop detected)"
            improve.append("Replace nested loops with a single-pass hash map lookup.")
        else:
            improve.append("Use a hash map (`dict`) to store seen values and indices.")
        if has_membership and has_sub_or_add and has_return_value:
            algo += 15
            strengths.append("Checks complement membership and returns matching result.")
        else:
            improve.append("Compute complement (`target - num`), check membership, and return indices.")
    elif problem_id == 3:  # PostgreSQL concurrency / deadlock prevention
        if any(fn in calls for fn in ("min", "max", "sorted")) or "order by" in lower:
            algo += 25
            strengths.append("Applies deterministic resource ordering to prevent lock-order deadlocks.")
        else:
            improve.append("Acquire account locks in deterministic order (e.g. `min`/`max` ID).")
        if any(k in lower for k in ("for update", "transaction", "lock", "begin")):
            algo += 25
            strengths.append("References transactional row locking semantics.")
        else:
            improve.append("Wrap balance updates inside a transaction with row-level locking (`SELECT ... FOR UPDATE`).")
        time_est = "O(1) DB round-trips (estimated — not executed)"
        space_est = "O(1) (estimated)"
    elif problem_id == 4:  # Cosine similarity
        has_dot = "dot" in calls or "@" in code or "sum" in calls
        has_norm = "norm" in calls or "sqrt" in calls
        has_div = any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) for n in ast.walk(tree))
        if has_dot:
            algo += 20
            strengths.append("Computes vector dot product.")
        else:
            improve.append("Compute the dot product between the two vectors.")
        if has_norm and has_div:
            algo += 20
            strengths.append("Normalizes dot product by vector magnitudes.")
        else:
            improve.append("Divide the dot product by the product of vector norms.")
        if has_guard:
            algo += 10
            strengths.append("Includes guard logic (e.g. zero-norm check).")
        else:
            improve.append("Guard against division by zero when a vector has zero magnitude.")
        time_est = "O(D) vector dimension (estimated — not executed)"
        space_est = "O(1) auxiliary (estimated)"
    else:  # Rate limiter in Python
        domain_hits = sum(1 for k in ("token", "bucket", "window", "redis", "limit", "time", "refill") if k in lower)
        if domain_hits >= 2:
            algo += 25
            strengths.append("Contains token-bucket/sliding-window state logic.")
        else:
            improve.append("Model token refill or sliding-window timestamps explicitly.")
        if has_hash_map or "redis" in lower:
            algo += 20
        if has_guard and has_return_value:
            algo += 10
        time_est = "O(1) per request (estimated — not executed)"
        space_est = "O(U) active users (estimated)"

    quality = 55
    if stmt_count >= 5:
        quality += 15
        strengths.append("Parses cleanly as valid Python AST with structured control flow.")
    if has_guard:
        quality += 15
    else:
        improve.append("Add edge-case guards for empty or invalid inputs.")
    if has_annotations:
        quality += 5
        strengths.append("Includes type annotations.")
    else:
        improve.append("Consider adding type annotations and unit tests.")
    if "todo" in lower:
        quality = max(35, quality - 15)
        improve.append("Resolve remaining TODO comments.")

    algo = min(95, max(0, algo))
    quality = min(95, max(0, quality))
    overall = round(algo * 0.45 + quality * 0.30 + comm_score * 0.25)

    verdict = (
        "Strong Hire (Static Rubric — Not Executed)" if overall >= 85
        else "Hire (Static Rubric — Not Executed)" if overall >= 70
        else "Borderline (Static Rubric — Not Executed)" if overall >= 50
        else "Needs Improvement / Did Not Pass"
    )

    improve.append("Note: Code was NOT executed against test cases; run unit tests to verify runtime correctness.")
    return Scorecard(
        overallScore=overall,
        algorithmScore=algo,
        codeQualityScore=quality,
        communicationScore=comm_score,
        timeComplexity=time_est,
        spaceComplexity=space_est,
        strengths=strengths,
        areasToImprove=improve,
        verdict=verdict,
    )


@app.get("/")
def root():
    return {
        "service": "HireAI Technical Interview Platform",
        "status": "OPERATIONAL",
        "evaluation_mode": "static_rubric_mock",
        "supported_roles": list(INTERVIEW_BANK.keys()),
        "version": "1.0.0",
    }


@app.get("/api/problems/{role}")
def get_problems(role: str):
    key = role.lower().strip()
    if key not in INTERVIEW_BANK:
        raise HTTPException(status_code=404, detail=f"Unknown role: {role}")
    return {"role": key, "problems": INTERVIEW_BANK[key]}


@app.post("/api/evaluate", response_model=Scorecard)
def evaluate_submission(req: EvaluateRequest):
    role_key = req.role.lower().strip()
    problems = INTERVIEW_BANK.get(role_key)
    if problems is None:
        raise HTTPException(status_code=404, detail=f"Unknown role: {req.role}")
    if not any(p["id"] == req.problemId for p in problems):
        raise HTTPException(status_code=404, detail=f"Unknown problemId {req.problemId} for role '{role_key}'")

    code = req.userCode.strip()
    comm_score, comm_strengths, comm_improve = _score_communication(req.spokenExplanation or "")

    looks_like_ts = (
        req.problemId == 1
        and "def " not in code
        and ("function " in code or "=>" in code or "const " in code)
    )
    if looks_like_ts:
        return _evaluate_ts_rate_limiter(code, comm_score, comm_strengths, comm_improve)

    return _evaluate_python_ast(code, req.problemId, comm_score, comm_strengths, comm_improve)
