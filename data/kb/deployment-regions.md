---
doc_id: deployment-regions
category: operations
title: Deployment Regions
---
# Deployment Regions

Orbitly runs in five regions. Every project lives in exactly one region, which you choose when you create the project. The region decides where the project's deployments run and where its data is stored.

## Available regions

| Region | Location | Paired region | Available since |
|--------|----------|---------------|-----------------|
| `us-east` | Virginia, USA | `us-west` | v1.0 |
| `us-west` | Oregon, USA | `us-east` | v1.0 |
| `eu-west` | Dublin, Ireland | `eu-central` | v1.0 |
| `eu-central` | Frankfurt, Germany | `eu-west` | v2.0 |
| `ap-south` | Mumbai, India | none yet | v2.2 |

Each region has its own endpoint, for example `https://eu-west.api.orbitly.example/v2`. The global endpoint `https://api.orbitly.example/v2` is served from `us-east`, and by default it forwards each request to the right region for you.

A project's region cannot be changed after creation. To move a project, clone it into the new region with `POST /v2/projects/{id}/clone`, switch your traffic over, then delete the old project.

## Data residency

By default, projects use `data_residency: standard`. Their data is stored in the project's region, but requests may pass through other regions on the way, for example when you call the global endpoint.

Enterprise workspaces can set `data_residency: strict` on a project. With strict residency, all project data, including deployments, logs, environment variables and backups, is stored and processed only inside the project's region. Requests for the project must be sent to that region's own endpoint. A request that arrives through another region's endpoint or through the global endpoint is not forwarded; it is rejected with `ERR_REGION_LOCKED` (HTTP 403).

```yaml
# project.yaml - keep everything for this project inside the EU
name: customer-portal
region: eu-central
data_residency: strict
```

To keep customer data inside the European Union, create the project in `eu-west` or `eu-central` and set `data_residency: strict`. Workspace-level records, such as the member list and billing details, are always stored in `us-east`, whatever the project settings. They contain no project data.

## Failover

Each region is paired with a second region. If a region has a major outage, Orbitly fails its projects over to the paired region. The recovery time objective (RTO) is 15 minutes and the recovery point objective (RPO) is 5 minutes, so at most the last 5 minutes of writes can be lost. While a failover is in progress, requests may return `ERR_UNAVAILABLE_503`; clients should retry them with backoff.

Projects with strict data residency fail over only when the paired region is in the same jurisdiction. The EU pair (`eu-west` and `eu-central`) and the US pair (`us-east` and `us-west`) both qualify. `ap-south` has no paired region yet, so its projects stay down until the region recovers. Orbitly plans to add a second Indian region in 2027.

## Choosing a region

Pick the region closest to most of your users, since every request pays for the distance it travels. If regulations require it, choose by jurisdiction first and latency second. Projects that cannot tolerate a long regional outage should avoid `ap-south` until it has a pair. If you use the Python SDK, set its `region` option to the project's region so that requests skip the global endpoint.
