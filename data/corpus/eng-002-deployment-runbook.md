---
id: eng-002
title: Deployment runbook for plant software
department: engineering
classification: internal
allowed_roles: [engineering, admin]
---

# Deployment runbook for plant software

How engineering deploys changes to the software running at the Brekkenes plant: the monitoring platform, the production planning service and the label printing service.

## Before you deploy

1. Connect to the FjordConnect VPN (see the IT guide); plant systems are not reachable from the public internet.
2. Make sure your change has an approved pull request with at least one reviewer.
3. Check the production calendar: **no deployments during the last two weeks of July** (summer shutdown maintenance) or on Friday afternoons.
4. Announce the deployment in the engineering channel 30 minutes before.

## Deployment windows

| System | Window | Rollback time |
|--------|--------|---------------|
| Monitoring platform | Tue-Thu 10:00-14:00 | 5 min |
| Production planning | Tue-Wed 13:00-15:00 | 15 min |
| Label printing | Only during line changeovers | 10 min |

## Steps

1. Tag the release in the repository.
2. The CI pipeline builds and runs the test suite; do not deploy if any test fails.
3. Deploy to the staging plant environment and run the smoke tests.
4. Deploy to production with the deploy tool. Monitor dashboards for 20 minutes.
5. Record the deployment in the change log.

## Monitoring checks after deployment

- All cold-room sensors report a heartbeat within the last 10 minutes.
- No "stale data" warnings on the dashboard.
- Label printers on every line print a test label.

## Rollback

If any check fails, roll back immediately and open an incident. Do not try to fix forward on plant systems.

## On-call

The engineering on-call rota covers nights and weekends. The on-call engineer must be able to connect to the VPN within 15 minutes.
