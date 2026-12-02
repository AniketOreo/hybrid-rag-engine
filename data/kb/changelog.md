---
doc_id: changelog
category: operations
title: Changelog
---
# Changelog

This page lists the changes in each Orbitly API version, newest first. The current version is v2.4.

## v2.4 (September 2026)

- **Breaking:** removed the legacy `X-Orbitly-Hmac` webhook header. Deliveries now carry only `Orbitly-Signature`. Endpoints that verified only the old header must switch to the new scheme.
- Raised the default Team plan quota from 300 to 600 requests per minute. Existing Team workspaces were moved to the new default automatically unless an admin had set a custom `quota_rpm`.
- Added the `ERR_REGION_LOCKED` error code for projects with strict data residency. Before v2.4 these requests failed with a generic `ERR_SCOPE_403`, which made the cause hard to find.
- Released Python SDK 3.4 with the `max_inflight_requests` setting.

## v2.3 (June 2026)

- Introduced webhook signatures with replay protection. The new `Orbitly-Signature` header signs the timestamp together with the raw body using HMAC-SHA256, and receivers should reject deliveries older than 5 minutes. The old `X-Orbitly-Hmac` header was deprecated but still sent alongside the new one until v2.4.
- Added the `rotation_grace_hours` option to key rotation, with a default of 24 hours. Before v2.3 the old secret stopped working the moment a key was rotated.
- Split `ERR_CONCURRENCY_429` out of `ERR_QUOTA_429`, so clients can tell "too many requests at once" apart from "too many requests this minute".

## v2.2 (March 2026)

- Launched the `ap-south` region in Mumbai. It has no paired failover region yet.
- Added the `billing` scope for API keys. Existing keys did not receive it automatically.
- Added the quota headers `X-Orbitly-Quota-Limit`, `X-Orbitly-Quota-Remaining` and `X-Orbitly-Quota-Reset` to every response.

## v2.1 (January 2026)

- Added the `Idempotency-Key` header for POST requests. Keys are stored for 24 hours.
- Added the `Retry-After` header to every 429 response.
- Added a `request_id` field to every error body.

## Versioning policy

Send the `Orbitly-Version` header to pin your integration to one API version, for example `Orbitly-Version: 2.3`. Requests without the header use the latest version, so production integrations should always pin one.

```bash
# pin a request to API v2.3
curl https://api.orbitly.example/v2/projects \
  -H "Authorization: Bearer $ORBITLY_API_KEY" \
  -H "Orbitly-Version: 2.3"
```

Orbitly announces a breaking change at least 3 months before it ships, by email to workspace owners and on this page. Each version stays available for at least 12 months after its successor is released, so v2.3 remains supported until at least September 2027. Additive changes, such as new fields, events or headers, can ship in any version without notice, so clients should ignore fields they do not recognise.
