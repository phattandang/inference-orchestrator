---
name: fix-patterns
description: Review the bad patterns the background scout collected in quality/bad-patterns.md, fix their shared root cause once, and add an automated check so they cannot return. Use for "fix the bad patterns", "review the pattern buffer", "what did the scout find".
---

# Fix bad patterns at the root

1. Read `quality/bad-patterns.md`. Confirm each open entry against the current code, by reproducing the failure where you can. The scout is sometimes wrong; say which entries are false.
2. Group the entries that share a cause. Prefer causes seen more than once. A false entry or a harmless one-off goes to **Rejected**, one line with the reason.
3. For each cause, pick the first option that works:
   1. Change the design or API so the mistake cannot be written.
   2. Let types reject it.
   3. Add a check to `quality/checks.py`.
   4. Add a test.
   5. Write a rule in prose, only for what needs judgment.
4. Show the user the causes, the evidence and your proposed fix for each. **Stop and wait for their go-ahead.**
5. Fix the cause everywhere it occurs, not only where the scout saw it.
6. For a new check, write the message for someone who has never seen the problem: what goes wrong, and what to do instead. Add a bad and a good example to `tests/test_quality.py`. Confirm that the check fails on the old code.
7. Move the entry to the **Fixed** table: the pattern, the root fix, and what stops it from returning.
8. Run all tests, then report what changed.

Never weaken or bypass a check to make it pass. If a check is wrong, tell the user.
