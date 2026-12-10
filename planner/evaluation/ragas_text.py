"""Answer text for RAGAS-style re-scoring (no dependencies).

RAGAS faithfulness splits the response into statements and checks each against the retrieved
contexts. So the response must hold the answer's *claims* only:
- no quotes: they are copied from the contexts and would make every answer look faithful;
- no open questions: "the documents don't settle X" is not a claim about the documents.
"""
from __future__ import annotations


def ragas_response(resp: dict) -> str:
    lines = [f"- {s.get('step', '')} {s.get('why', '')}".rstrip() for s in resp.get("plan", [])]
    lines += [f"- Not allowed: {n.get('what', '')} Alternative: {n.get('alternative', '')}".rstrip()
              for n in resp.get("not_allowed", [])]
    return "\n".join(lines)
