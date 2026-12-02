---
doc_id: getting-started
category: guides
title: Getting Started
---
# Getting Started with Orbitly

Orbitly is a cloud API platform for running and monitoring backend services. You work with it through a REST API at `https://api.orbitly.example/v2`, through the official SDKs, or through the web console. This guide takes you from an empty account to your first successful API call in about ten minutes.

## Workspaces and projects

Everything in Orbitly lives inside a **workspace**. A workspace is the billing account: it has one plan (Free, Team or Enterprise), one invoice, one requests-per-minute quota and one member list. Most companies need a single workspace. Agencies often create one workspace per client so that invoices stay separate.

Inside a workspace you create **projects**. A project groups related resources: deployments, webhooks, environment variables and logs. Each project belongs to exactly one deployment region, chosen when the project is created. You cannot move a project to another region later, but you can clone it into a new region. The Free plan allows 2 projects per workspace, the Team plan allows 25, and Enterprise has no fixed limit.

Members are invited at the workspace level and given one of four roles:

- **Owner**: full control, including billing and deleting the workspace.
- **Admin**: manages members, API keys and limits, but cannot delete the workspace.
- **Developer**: creates and edits projects and deployments.
- **Viewer**: read-only access to projects and logs.

## Create an API key

API requests are authenticated with API keys. Open **Settings > API Keys** in the console and click **New key**. Give the key a name, pick its scopes and choose whether it is a test key or a live key. Test keys start with `orb_test_` and only touch sandbox data, so they are safe for experiments. Live keys start with `orb_live_` and act on real resources.

The full key is shown only once. Copy it into a secret manager or a local `.env` file right away: Orbitly stores only a hash of the key and cannot show it to you again. The Authentication guide covers scopes, OAuth apps and key rotation in detail.

## Make your first API call

The quickest check is to list the projects in your workspace. Send the key in the `Authorization` header as a bearer token:

```bash
# list the projects in the workspace that owns this key
export ORBITLY_API_KEY="orb_test_..."
curl https://api.orbitly.example/v2/projects \
  -H "Authorization: Bearer $ORBITLY_API_KEY"
```

A brand-new workspace returns an empty list:

```json
{"data": [], "has_more": false}
```

If you get `ERR_AUTH_401` instead, the key is missing, mistyped or has been revoked. If you get `ERR_QUOTA_429`, you are sending requests faster than your plan allows; the Rate Limits guide explains what to do.

The same call with the Python SDK looks like this:

```python
from orbitly import Client

client = Client()  # reads ORBITLY_API_KEY from the environment
for project in client.projects.list():
    print(project.id, project.region)
```

## Next steps

Once your first call works, most teams continue in this order:

1. Create a project with `POST /v2/projects` and pick a region close to your users. The Deployment Regions guide lists the options and explains data residency.
2. Add retry logic before going to production. Networks fail now and then, and the Retries and Idempotency guide shows how to retry without doing the same work twice.
3. Register a webhook endpoint so your systems hear about deployments and failures as they happen.
4. Check your plan's limits under **Billing > Limits** so a traffic spike does not surprise you.

This documentation describes API v2.4, the current version. The changelog lists what changed in each earlier version.
