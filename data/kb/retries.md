---
doc_id: retries
category: api
title: Retries and Idempotency
---
# Retries and Idempotency

Networks drop connections, servers restart and quotas fill up. A production client must retry the requests that can succeed on a second attempt, and must make sure that a retry never performs the same action twice.

## When to retry

Retry only when the failure is temporary:

- `ERR_QUOTA_429` and `ERR_CONCURRENCY_429`: wait for `Retry-After` first.
- `ERR_INTERNAL_500`, `ERR_UNAVAILABLE_503`, and HTTP 502 or 504 from a proxy.
- Connection resets and timeouts where no response arrived at all.

Never retry `ERR_BAD_REQUEST_400`, `ERR_AUTH_401`, `ERR_SCOPE_403`, `ERR_REGION_LOCKED`, `ERR_NOT_FOUND_404`, `ERR_CONFLICT_409` or `ERR_PAYLOAD_413`. These need a change to the request, and retrying them only burns quota.

A timeout is the dangerous case. When no response arrives, the client cannot tell whether Orbitly never received the request or finished it and the reply was lost. Retrying blindly could create a second deployment or a second webhook. Idempotency keys, described below, solve this.

## Exponential backoff

Wait longer after each failed attempt, and add randomness so that many clients do not retry at the same moment. Orbitly recommends "full jitter" backoff:

- base delay: 0.5 seconds
- multiplier: 2 per attempt
- maximum delay (cap): 30 seconds
- maximum attempts: 5

If the response has a `Retry-After` header, wait at least that long, even if the backoff formula gives a shorter delay.

```python
import random
import time

def backoff_delay(attempt, retry_after=None, base=0.5, cap=30.0):
    # full jitter: pick a random delay between 0 and the exponential ceiling
    ceiling = min(cap, base * (2 ** attempt))
    delay = random.uniform(0, ceiling)
    # never retry sooner than the server asked
    if retry_after is not None:
        delay = max(delay, float(retry_after))
    return delay

for attempt in range(5):
    response = send_request()
    if response.status_code not in (429, 500, 502, 503, 504):
        break
    time.sleep(backoff_delay(attempt, response.headers.get("Retry-After")))
```

## Idempotency keys

A POST request can carry an `Idempotency-Key` header: any unique string of up to 255 characters. A random UUID v4 is the usual choice. Orbitly remembers each key, together with the response it produced, for 24 hours.

If a request arrives with a key Orbitly has already seen and the same body, Orbitly does not run it again. It returns the stored response and adds the header `Idempotent-Replayed: true`. This makes it safe to retry a POST after a timeout: either the first attempt never arrived and the retry does the work, or it did arrive and the retry receives the original result.

Generate the key once per logical operation, before the first attempt, and reuse it for every retry of that operation. A new key on each retry defeats the purpose. Reusing a key with a different body returns `ERR_CONFLICT_409`, because that almost always means a bug in the client.

GET, PUT and DELETE requests are idempotent by nature, so they do not need the header: repeating them leaves the system in the same state. Idempotency keys were introduced in v2.1.

## Safe retry checklist

- Retry only temporary errors, and at most 5 times.
- Use exponential backoff with full jitter, capped at 30 seconds.
- Respect `Retry-After` when it is present.
- Send an `Idempotency-Key` on every POST and keep it the same across retries.
- Log the `request_id` of each failed attempt.

The official SDKs follow this checklist automatically. See the Python SDK guide for its settings.
