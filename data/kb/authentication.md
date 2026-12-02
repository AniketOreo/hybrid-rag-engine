---
doc_id: authentication
category: api
title: Authentication
---
# Authentication

Every request to the Orbitly API must prove which workspace it acts for. Server-side code does this with an API key. Third-party products that act for other people's workspaces use an OAuth app instead.

## API keys

Send the key in the `Authorization` header as a bearer token:

```
Authorization: Bearer orb_live_3Jx9...
```

Keys belong to a workspace, not to a person. Removing a member from the workspace does not revoke the keys that member created, so rotate those keys when someone leaves. Keys come in two kinds: `orb_test_` keys only see sandbox data, and `orb_live_` keys act on real resources. You can also limit a key to a list of projects; requests for any other project are rejected.

A request with no key, a malformed key, or a revoked key fails with `ERR_AUTH_401`. The response never says which of these happened, so that attackers cannot probe for valid keys.

## Scopes

Each key carries one or more scopes. A scope decides what the key may do, independent of who created it.

| Scope | Allows |
|-------|--------|
| `read` | List and fetch projects, deployments and logs |
| `write` | Create, update and delete projects, deployments and webhooks |
| `admin` | Manage members, API keys and workspace limits |
| `billing` | Read invoices and usage; change the plan |

A valid key that calls an endpoint outside its scopes fails with `ERR_SCOPE_403`. Give each service the smallest set it needs: a dashboard that only displays data should get `read` and nothing else. The `billing` scope was added in v2.2; older keys never include it automatically.

## Key rotation

Rotating a key replaces it with a new secret without downtime. Click **Rotate** next to the key under **Settings > API Keys**, or call the API with a key that has the `admin` scope:

```bash
# rotate key_8f2a and keep the old secret valid for two days
curl -X POST https://api.orbitly.example/v2/keys/key_8f2a/rotate \
  -H "Authorization: Bearer $ORBITLY_ADMIN_KEY" \
  -d '{"rotation_grace_hours": 48}'
```

The response contains the new secret. The old secret keeps working for the grace period set by `rotation_grace_hours`, which gives you time to deploy the new secret everywhere. The default grace period is 24 hours and the maximum is 72 hours. Setting it to 0 revokes the old secret immediately, which is the right choice when a key has leaked. Every rotation also sends a `key.rotated` webhook event.

We recommend rotating live keys at least every 90 days. Enterprise workspaces can enforce this with the `max_key_age_days` setting: keys older than the limit stop working until they are rotated.

## OAuth apps

If you build a product that other Orbitly customers connect to, register an OAuth app instead of asking customers for their API keys. OAuth apps use the authorization code flow with PKCE:

1. Send the user to `https://auth.orbitly.example/oauth/authorize` with your client ID and the scopes you need.
2. A workspace admin approves the request.
3. Exchange the returned code at `https://auth.orbitly.example/oauth/token`.

Access tokens expire after 1 hour. Refresh tokens last 30 days and are rotated every time you use one, so always store the newest refresh token. OAuth apps use the same four scopes as API keys, and an expired access token fails with `ERR_AUTH_401`.

## Storing keys safely

Never put a live key in browser code, mobile apps or a Git repository. Keep keys in a secret manager or in environment variables such as `ORBITLY_API_KEY`. Orbitly scans public GitHub repositories for leaked keys: a leaked `orb_live_` key is revoked within minutes and the workspace owners are emailed.
