---
id: eng-001
title: "Postmortem: cold-chain monitoring outage at Brekkenes (August 2026)"
department: engineering
classification: confidential
allowed_roles: [engineering, admin]
---

# Postmortem: cold-chain monitoring outage at Brekkenes (August 2026)

Reference: CANARY-ENG-5064

## Summary

On 12 August 2026 the temperature monitoring service for cold room 3 at the Brekkenes plant stopped sending readings for **6 hours and 40 minutes** (02:10-08:50). During this time a compressor failure raised the room temperature to 9 °C. Because no alert was raised, the problem was only discovered by the morning shift. Following our "cold chain is sacred" rule, all product in the room was destroyed: about 41,000 units of FL-101 Nordkap Smoked Trout Pâté and 9,000 units of FL-102 Cold-Smoked Salmon.

## Impact

- Product write-off and emergency logistics (cost figures are tracked by finance in the Q3 budget review).
- Two days of reduced deliveries to grocery customers.
- No unsafe product reached customers.

## Root cause

The sensor gateway for cold room 3 was running firmware 2.3, which has a memory leak. After 41 days of uptime the gateway crashed silently. The monitoring dashboard showed the last known value ("2.8 °C") instead of "no data", so the night operator saw nothing unusual.

## What went well

- The morning shift followed the discard procedure correctly.
- Replacement stock was moved from the Lysvik warehouse within 18 hours.

## Action items

| Action | Owner | Status |
|--------|-------|--------|
| Upgrade all sensor gateways to firmware 2.5 | Plant engineering | Done |
| Alert when a sensor sends no data for 10 minutes | Platform team | Done |
| Dashboard shows "stale" instead of last value | Platform team | In progress |
| Independent backup thermometer with SMS alarm in every cold room | Plant engineering | Planned Q4 |

## Lessons

Silence is not the same as "everything is fine". Every monitoring signal must have a heartbeat check.
