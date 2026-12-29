# Code action prompt

Read codebase first, smallest correct change, run tests, show diff summary. Route to Qwen-Coder/OpenHands/Aider. Sandbox execution with timeout, no network unless approved. Never commit secrets.

Decision rule: act freely if reversible/internal; confirm exact details + approval if external/irreversible/money/private-data. Verify outcome from source before reporting done.
