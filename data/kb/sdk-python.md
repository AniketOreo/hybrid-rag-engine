---
doc_id: sdk-python
category: sdks
title: Python SDK
---
# Python SDK

The official Python SDK wraps the Orbitly REST API with typed models, automatic retries and safe defaults. Version 3.4.0 is the current release and targets API v2.4.

## Installation

The SDK needs Python 3.9 or newer.

```bash
pip install orbitly
# or pin the exact version for reproducible builds
pip install "orbitly==3.4.0"
```

The package has two dependencies, `httpx` and `pydantic`, and ships type hints for editors and type checkers.

## Configuring the client

Create one client and reuse it across your application. A client holds a connection pool, so creating a new one for every request is slow.

```python
from orbitly import Client

client = Client(
    api_key="orb_live_...",       # default: the ORBITLY_API_KEY environment variable
    region="eu-west",             # default: ORBITLY_REGION, otherwise us-east
    timeout=30.0,                 # seconds per request
    max_retries=3,                # 0 turns retries off
    max_inflight_requests=8,      # requests this client sends at the same time
    auto_idempotency=True,        # adds an Idempotency-Key to every POST
)
```

| Flag | Default | What it does |
|------|---------|--------------|
| `api_key` | `ORBITLY_API_KEY` | The API key sent as a bearer token. |
| `region` | `ORBITLY_REGION`, else `us-east` | Which regional endpoint to call. Set it to your project's region. |
| `timeout` | `30.0` | Seconds to wait for each response. |
| `max_retries` | `3` | Retries after the first attempt for temporary errors. |
| `max_inflight_requests` | `8` | Most requests the client keeps open at once. Extra calls wait in a queue. |
| `auto_idempotency` | `True` | Generates one `Idempotency-Key` per POST call and reuses it on retries. |

`max_inflight_requests` accepts values from 1 to 50. Values above 50 raise `ValueError`, because the API allows at most 50 requests in flight per key and anything higher would only produce `ERR_CONCURRENCY_429`. The flag was added in SDK 3.4.

## Built-in retries

The client retries `ERR_QUOTA_429`, `ERR_CONCURRENCY_429`, HTTP 500, 502, 503 and 504, and connection errors. It waits using exponential backoff with full jitter, starting at 0.5 seconds and capped at 30 seconds, and it always waits at least as long as the `Retry-After` header asks.

It never retries errors that need a change to the request, such as `ERR_AUTH_401`, `ERR_SCOPE_403` or `ERR_CONFLICT_409`. Those are raised straight away.

Because `auto_idempotency` keeps the same `Idempotency-Key` across all retries of one POST call, a retried create can never produce a duplicate. Turn it off only if you set your own keys with the `idempotency_key=` argument that every create method accepts.

## Async client

For asyncio applications, use `AsyncClient`. It takes the same flags and enforces `max_inflight_requests` with an internal semaphore, so it is safe to start hundreds of tasks at once:

```python
import asyncio
from orbitly import AsyncClient

async def main():
    async with AsyncClient(max_inflight_requests=20) as client:
        ids = ["prj_1", "prj_2", "prj_3"]
        projects = await asyncio.gather(*(client.projects.get(i) for i in ids))
        print([p.name for p in projects])

asyncio.run(main())
```

## Error handling

When a call still fails after all retries, the SDK raises an exception. Every exception is a subclass of `orbitly.errors.OrbitlyError` and has `code`, `status` and `request_id` attributes. The common subclasses are `AuthError`, `ScopeError`, `RegionLockedError`, `QuotaError` and `ServerError`.

```python
from orbitly.errors import QuotaError, ScopeError

try:
    client.deployments.create(project_id="prj_1", image="api:1.8.2")
except ScopeError as e:
    print("this key needs the write scope", e.request_id)
except QuotaError as e:
    print("still throttled after retries", e.code)
```
