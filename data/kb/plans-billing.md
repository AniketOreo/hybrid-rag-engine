---
doc_id: plans-billing
category: billing
title: Plans and Billing
---
# Plans and Billing

Orbitly has three plans. Each workspace is on exactly one plan, and the plan sets its limits, features and support level.

## Plan comparison

| | Free | Team | Enterprise |
|---|---|---|---|
| Price | $0 | $49 per member per month | Custom annual contract |
| Requests per minute | 60 | 600 (adjustable to 1,200) | 6,000 (up to 20,000) |
| Included requests per month | 100,000 | 5 million | Set in contract |
| Projects | 2 | 25 | Unlimited |
| Members | 3 | Unlimited | Unlimited |
| Single sign-on (SAML) | No | No | Yes, with SCIM |
| Audit log retention | None | 30 days | 1 year |
| Strict data residency | No | No | Yes |
| Support | Community forum | Email, 1 business day | 24/7, 1-hour response for outages |
| Uptime SLA | None | 99.9% | 99.95% |

The per-minute quota and the monthly volume are separate limits. The per-minute quota protects the platform from bursts and is enforced with `ERR_QUOTA_429`. The monthly volume decides what you pay. Paying for overage never lifts the per-minute quota.

## Single sign-on

Single sign-on with SAML 2.0 is available only on the Enterprise plan. It works with Okta, Microsoft Entra ID, Google Workspace and any other SAML 2.0 identity provider. Enterprise workspaces also get SCIM provisioning, so people added to or removed from a group in your identity provider are added to or removed from the workspace automatically.

Once SSO is set up, an owner can switch on **Enforce SSO**. After that, members can only sign in through the identity provider, and password logins are disabled for everyone except one break-glass owner account.

Team plan members can sign in with a Google account, but this is a convenience, not SSO: the workspace cannot require it, and there is no SCIM provisioning.

## Overages

What happens when a workspace uses more than its included monthly requests depends on the plan:

- **Free**: requests beyond 100,000 in a month are rejected with `ERR_QUOTA_429`. The `Retry-After` header counts the seconds until the next billing month starts.
- **Team**: requests keep working and are billed at $0.80 per additional 10,000 requests, charged on the next invoice.
- **Enterprise**: overage terms are set in the contract.

Admins can set a monthly spending cap under **Billing > Limits**. When the cap is reached, the workspace behaves like a Free workspace until the month ends.

## Invoices and payment

Invoices are issued on the first day of each month. They cover the member seats for the coming month and any overage from the month that just ended. Free and Team workspaces pay by card. Enterprise workspaces can pay by bank transfer with 30-day payment terms.

Download invoices from **Billing > Invoices**, or fetch them with an API key that has the `billing` scope:

```bash
# list the last 12 invoices
curl "https://api.orbitly.example/v2/billing/invoices?limit=12" \
  -H "Authorization: Bearer $ORBITLY_BILLING_KEY"
```

Each paid invoice also sends an `invoice.paid` webhook event, which is useful for keeping your own accounting system in sync.

## Changing plans

Upgrades take effect immediately, and the first invoice is prorated for the rest of the month. Downgrades take effect at the end of the current billing month. Before downgrading, make sure the workspace fits the smaller plan: a workspace with more than 2 projects cannot move to Free until the extra projects are deleted.
