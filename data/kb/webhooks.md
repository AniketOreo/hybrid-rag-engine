---
doc_id: webhooks
category: integrations
title: Webhooks
---
# Webhooks

Webhooks let Orbitly tell your systems about events as they happen, instead of your code polling the API. When an event occurs, Orbitly sends an HTTPS POST with a JSON body to an endpoint you register.

## Events

| Event | Sent when |
|-------|-----------|
| `project.created` | A project is created in the workspace |
| `deployment.succeeded` | A deployment finishes and is serving traffic |
| `deployment.failed` | A deployment fails or is rolled back |
| `key.rotated` | An API key is rotated |
| `invoice.paid` | An invoice is paid |
| `quota.exceeded` | The workspace receives more than 100 `ERR_QUOTA_429` responses within 5 minutes |

Register an endpoint with `POST /v2/webhooks`, giving its URL and the events it wants. The response contains a signing secret that starts with `whsec_`. Like API keys, the secret is shown only once.

Every event body has an `id` such as `evt_4Rn81x`, a `type`, a `created_at` timestamp and a `data` object.

## Verifying signatures

Anyone who learns your endpoint URL can send it requests, so check that each one really came from Orbitly. Every delivery carries an `Orbitly-Signature` header:

```
Orbitly-Signature: t=1767225600,v1=5257a869e7ecebeda32affa62cdca3fa51cad7e77a0e56ff536d0ce8e108d8bd
```

To verify it:

1. Split the header into the timestamp `t` and the signature `v1`.
2. Build the signed payload: the timestamp, a full stop, then the raw request body, exactly as received.
3. Compute an HMAC-SHA256 of that payload with your signing secret, and compare it with `v1` using a constant-time comparison.
4. Reject the request if `t` is more than 300 seconds old. This stops an attacker from replaying a captured request later.

```python
import hashlib
import hmac
import time

def verify(raw_body: bytes, header: str, secret: str, tolerance: int = 300) -> bool:
    # header looks like "t=1767225600,v1=5257a8..."
    parts = dict(item.split("=", 1) for item in header.split(","))
    timestamp, signature = parts["t"], parts["v1"]
    if abs(time.time() - int(timestamp)) > tolerance:
        return False
    payload = timestamp.encode() + b"." + raw_body
    expected = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)
```

Always verify against the raw bytes. Parsing the JSON and serialising it again changes spacing and key order, and the signature will not match.

## Signature scheme history

Before v2.3, deliveries were signed with an `X-Orbitly-Hmac` header. It was an HMAC of the body alone, with no timestamp, so a captured request could be replayed at any time and still pass verification.

Version 2.3 introduced the `Orbitly-Signature` header described above, which signs the timestamp together with the body and so allows replay protection. During the transition Orbitly sent both headers on every delivery. Version 2.4 removed `X-Orbitly-Hmac` completely, so endpoints that still check only the old header now reject every delivery.

When you roll a signing secret, Orbitly signs with both the old and the new secret for 24 hours, and the header contains two `v1` entries. Accept the request if either one matches.

## Delivery and retries

Your endpoint must return a 2xx status within 10 seconds. Anything else, including a timeout, counts as a failure, and Orbitly retries on this schedule after the first attempt: 1 minute, 5 minutes, 30 minutes, 2 hours, 6 hours, 12 hours and 24 hours. That is 7 retries spread over roughly two days. If every retry fails, the event is marked as failed and can be redelivered by hand from the console.

An endpoint with no successful delivery for 3 days in a row is disabled automatically, and the workspace owners are emailed.

Delivery is at-least-once and events can arrive out of order. Store the event `id` and skip any event you have already processed, and return 2xx quickly, doing slow work in a background job.
