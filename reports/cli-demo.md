# CLI verification

Both dispute invocations used one temporary SQLite ledger. Exactly one row was persisted. No key was configured, so the asks used deterministic intent and BM25.

## Annual waiver JSON

~~~json
{
  "trace_id": "tr-cd243ff567a84ec8aaca8e60e47861d6",
  "request_key": "7fe1412131e74b56b0a64b6562d0c935",
  "outcome": "answer",
  "claims": [
    {
      "text": "Your Signature card spend this card year is ₹1,62,000.",
      "sources": [
        "A1",
        "A2"
      ]
    },
    {
      "text": "The Signature annual fee waiver requires ₹4,00,000 in card-year spend.",
      "sources": [
        "P1",
        "A1"
      ]
    },
    {
      "text": "Your spend is below the threshold by ₹2,38,000.",
      "sources": [
        "P1",
        "A1",
        "A2"
      ]
    }
  ],
  "sources": [
    {
      "id": "A1",
      "kind": "account",
      "label": "Your card product"
    },
    {
      "id": "A2",
      "kind": "account",
      "label": "Your card-year spend"
    },
    {
      "id": "P1",
      "kind": "policy",
      "label": "POL-FEE-007 v5.1 · annual-signature"
    }
  ],
  "notice": "posting_unverified",
  "request_status": "none",
  "receipt": null
}
~~~

## First dispute

~~~text
You can raise a dispute within 60 days of the statement containing the transaction. [1]
Provisional credit is applied within 5 working days for card-present fraud claims. [1]
For other dispute categories, provisional credit is applied within 10 working days. [1]
While a dispute is open, you should receive a status update at least every 15 days. [1]
I opened request SR-D2E7A12F639E415FA614FBB5BEA05606 with DISPUTES. [3]
The service response target is 2 working days. [2]
[1] POL-SVC-005 v2.6 · body
[2] POL-SVC-006 v1.9 · dispute
[3] Confirmed service request receipt
Trace tr-833bea7143b84c7b98db3050d82c2994 · Request key demo-dispute-01
~~~

## Replay

~~~text
You can raise a dispute within 60 days of the statement containing the transaction. [1]
Provisional credit is applied within 5 working days for card-present fraud claims. [1]
For other dispute categories, provisional credit is applied within 10 working days. [1]
While a dispute is open, you should receive a status update at least every 15 days. [1]
Your existing request is SR-D2E7A12F639E415FA614FBB5BEA05606 with DISPUTES. [3]
The service response target is 2 working days. [2]
[1] POL-SVC-005 v2.6 · body
[2] POL-SVC-006 v1.9 · dispute
[3] Confirmed service request receipt
Trace tr-25e90d3127394d8991167701889721d5 · Request key demo-dispute-01
~~~

## Live preflight

| Command | Exit | Stderr |
|---|---:|---|
| Index | 2 | Set GOOGLE_API_KEY in .env for live mode. |
| Provider smoke | 2 | Set GOOGLE_API_KEY in .env for live mode. |
| Live evaluation | 2 | Set GOOGLE_API_KEY in .env for live mode. |

[Interactive traces](cli-traces.jsonl)
