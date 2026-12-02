---
doc_id: errors
category: api
title: Errors
---
# Errors

When a request fails, Orbitly returns an HTTP status code and a JSON body that explains what went wrong. This page lists every error code in API v2.4 and says whether retrying can help.

## Error format

All errors use the same shape:

```json
{
  "error": {
    "code": "ERR_SCOPE_403",
    "message": "This API key does not have the write scope.",
    "request_id": "req_K2v8Pq1Z",
    "docs_url": "https://docs.orbitly.example/errors#ERR_SCOPE_403"
  }
}
```

The `code` field is stable and safe to use in program logic. The `message` field is meant for people and may change between versions, so never match on its text. The `request_id` identifies the request in Orbitly's logs; always log it, because support needs it to investigate.

## Error code reference

| Code | HTTP | Meaning | Retry? |
|------|------|---------|--------|
| `ERR_BAD_REQUEST_400` | 400 | The JSON is malformed or a field is invalid. The message names the field. | No |
| `ERR_AUTH_401` | 401 | The API key is missing, malformed or revoked, or the OAuth access token has expired. | No |
| `ERR_SCOPE_403` | 403 | The key is valid but lacks the scope this endpoint needs, for example `write` or `admin`. | No |
| `ERR_REGION_LOCKED` | 403 | The project uses strict data residency and the request was sent to another region's endpoint. | No, resend to the project's region |
| `ERR_NOT_FOUND_404` | 404 | The resource does not exist or the key cannot see it. | No |
| `ERR_CONFLICT_409` | 409 | An `Idempotency-Key` was reused with a different request body, or a resource with that name already exists. | No |
| `ERR_PAYLOAD_413` | 413 | The request body is larger than 5 MB. | No |
| `ERR_QUOTA_429` | 429 | The workspace exceeded its requests-per-minute quota. | Yes, after `Retry-After` |
| `ERR_CONCURRENCY_429` | 429 | One API key has more than 50 requests in flight. | Yes, after `Retry-After` |
| `ERR_INTERNAL_500` | 500 | An unexpected error inside Orbitly. | Yes, with backoff |
| `ERR_UNAVAILABLE_503` | 503 | The region is temporarily unavailable or failing over. | Yes, with backoff |

`ERR_NOT_FOUND_404` is also returned when a key restricted to certain projects asks for a different project. Orbitly does this on purpose so that a restricted key cannot discover which projects exist.

## Client errors and server errors

Errors in the 400 range mean the request itself must change before it can succeed. Sending the same request again returns the same error, so fix the cause instead: check the key, add the missing scope, correct the field, or send the request to the right region. The two 429 codes are the exception. They describe a temporary condition, and the request will succeed once you slow down.

Errors in the 500 range mean something went wrong on Orbitly's side. They are usually brief. Retry them with exponential backoff, and attach an `Idempotency-Key` to POST requests so that a retry never creates a second resource. The Retries and Idempotency guide explains both.

## Getting help

If an error persists, check the status page at `https://status.orbitly.example` for incidents in your region. When you contact support, include the `request_id`, the time of the request with its time zone, and the endpoint you called. Team plan workspaces get an email reply within one business day. Enterprise workspaces get a response within one hour for production outages.
