from planner.evaluation.ragas_text import ragas_response


def test_ragas_response_keeps_claims_only():
    resp = {"plan": [{"step": "Register the algo.", "why": "Exchange approval is required.",
                      "citations": [{"quote": "every algo shall be approved by the exchange"}]}],
            "not_allowed": [{"what": "Shared API keys.", "alternative": "One key per client.",
                             "citations": [{"quote": "no open APIs"}]}],
            "open_questions": [{"question": "Crypto algos?", "why_unclear": "Not covered."}]}
    text = ragas_response(resp)
    assert "Register the algo. Exchange approval is required." in text
    assert "Not allowed: Shared API keys. Alternative: One key per client." in text
    assert "approved by the exchange" not in text and "no open APIs" not in text  # quotes excluded
    assert "Crypto" not in text  # open questions are not claims
