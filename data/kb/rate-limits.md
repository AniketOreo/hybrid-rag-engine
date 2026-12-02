---
doc_id: rate-limits
category: api
title: Rate Limits
---
# Rate Limits

Every Orbitly workspace has a requests-per-minute (RPM) quota set by its plan. The quota is shared by every API key and every project in the workspace, and it is measured over a sliding 60-second window rather than a fixed clock minute.

## Plan quotas

| Plan | Default quota | Adjustable up to |
|------|---------------|------------------|
| Free | 60 RPM | 60 RPM (fixed) |
| Team | 600 RPM | 1,200 RPM |
| Enterprise | 6,000 RPM | 20,000 RPM by contract |

Short bursts are allowed: a workspace may exceed its quota by a factor of 1.5 (the `burst_multiplier`) for up to 10 seconds. After that the normal quota applies again.

Separately from the workspace quota, each API key may have at most 50 requests in flight at the same time. This concurrency limit protects the platform from a single runaway client.

## ERR_QUOTA_429

Orbitly returns HTTP 429 with error code `ERR_QUOTA_429` when a workspace exceeds its RPM quota, including the burst allowance. The response includes a `Retry-After` header: the number of whole seconds to wait before sending the next request.

```json
{
  "error": {
    "code": "ERR_QUOTA_429",
    "message": "Workspace quota of 600 requests per minute exceeded.",
    "request_id": "req_7Hq2LmA9"
  }
}
```

Rejected requests do not count against the quota, but retrying straight away will only be rejected again. Wait at least as long as `Retry-After` says, then retry with exponential backoff as described in the Retries and Idempotency guide.

The most common causes are a batch job that starts all at once, a retry loop with no backoff, and many workers sharing one workspace without coordinating. When one key has more than 50 requests in flight, Orbitly returns `ERR_CONCURRENCY_429` instead. It also carries a `Retry-After` header, usually of 1 second.

## Quota headers

Every response, successful or not, carries three headers that let a client slow down before it is throttled:

- `X-Orbitly-Quota-Limit`: the workspace quota in RPM.
- `X-Orbitly-Quota-Remaining`: requests left in the current 60-second window.
- `X-Orbitly-Quota-Reset`: seconds until the oldest request leaves the window.

A well-behaved client watches `X-Orbitly-Quota-Remaining` and pauses when it gets close to zero. These headers were added in v2.2.

## Raising your limit

Workspace admins can raise `quota_rpm` under **Billing > Limits**, up to the maximum for the plan. The Free plan quota cannot be changed. Requests above the monthly volume included in your plan are billed as overage, as described in Plans and Billing; raising the RPM quota does not change the price per request.

You can also set a lower limit per key with `key_rpm`, so that one noisy service cannot use up the whole workspace quota. Limits can be managed as code:

```yaml
# limits.yaml - applied with: orbitly limits apply limits.yaml
limits:
  quota_rpm: 900
  keys:
    reporting-service:
      key_rpm: 120
```

Enterprise customers who need more than 20,000 RPM should contact their account manager.
