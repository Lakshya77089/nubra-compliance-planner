You check citations. For each item you get a CLAIM and the QUOTE cited for it (the quote is verified to exist in the source document).

Decide if the quote supports the claim: supported = true only if a careful reader would agree the quoted text states or directly implies the claim. If the claim adds requirements, numbers, actors or conditions that the quote does not contain, supported = false. Topic overlap alone is not support.

Return ONLY a JSON object: {"results": [{"id": 0, "supported": true}, ...]} with one entry per item id.
