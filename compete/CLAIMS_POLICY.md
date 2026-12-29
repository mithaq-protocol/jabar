# Public claims policy — zero lies

Every public claim about JABAR/Mithaq must pass: **true today, provable
on demand, labeled with its limits.** If proof doesn't exist yet, the
claim waits.

## Allowed claims (with required proof attached)
| Claim | Proof required |
|---|---|
| "Open system you own; runs on your phone/server, offline" | Link to code + Termux/offline demo |
| "118 open components, no API key for the core" | registry.json + /health output |
| "Arabic dialects: Libyan, Egyptian, Gulf, Levantine, Maghrebi personas" | Persona list; dialect quality only as eval-measured |
| "Mithaq risk-check: allow/review/block before agent deals" | Tested endpoint; demo request/response |
| "Escrow proven on Ethereum Sepolia testnet" | Contract address + tx; always say testnet, not real money |
| "59/59 tests pass" (or current count) | Test run output with date |
| "Free core; zero marginal cost self-hosted" | Pricing page; note hosting/hardware costs if any |
| Eval results | Full table + raw responses + date + model versions (RUBRIC.md) |

## Forbidden claims (never, in any language)
- "Stronger/smarter than Claude/GPT/Gemini" without a measured, published
  head-to-head report — and even then only per-category, never blanket.
- "Unlimited / no restrictions / unrestricted AI."
- Invented users, customers, revenue, downloads, or "millions."
- Invented benchmark scores, or estimates presented as measurements.
- "Real money / mainnet" for anything on testnet; "audited" without a
  named external audit report.
- "Guaranteed" income, investment, prizes, or safety.
- Competitor claims (Zaka/giants) beyond sourced, dated public facts.
- "Our own model" for a base model we didn't train: say "open model we
  run" until JABAR-1 weights exist; then name base + what we trained.

## Required labels
- Estimates → `ESTIMATE` / «تقدير». Roadmap → «خطة» with date. Mock/demo
  mode → stated in the UI and in any screenshot/video.
- AI assistance in building/competitions → disclosed where rules ask.

## Enforcement
Before publishing (site, Devpost, social, pitch): check each sentence
against this file. One false claim costs more trust than ten true ones
earn — trust is the product (Mithaq).
