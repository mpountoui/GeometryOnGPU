---
name: retro
description: End-of-session review of how the work was done: finds tasks in this conversation that repeat and should become a skill, agent, script or CLAUDE.md line, and existing skills or agents that today's work made outdated. Proposes, never creates. Use when the user runs /retro or asks whether a new skill or agent is needed.
---

# Session retrospective

The goal is fewer, better tools, not more. "Nothing to add" is a normal result. Propose only; create or
change nothing until the user agrees to a proposal.

## 1. What this session did

Go through the conversation and list:

- each task, in a few words;
- the parts done by hand in several steps, or redone after a correction (a check that failed, a step
  forgotten, a rule broken and fixed afterwards): these are the candidates;
- corrections the user made to how the work was done.

## 2. Evidence that it repeats

CLAUDE.md's rule: a workflow becomes a tool once it has been done by hand twice. For each candidate,
look for an earlier time, and name it:

- earlier in this conversation;
- `git log --oneline` (commit messages of the same kind of work);
- `docs/gpu-plan.md` (steps with the same pattern), `docs/benchmarks.md` (repeated runs and comparisons).

A candidate without a second occurrence is not proposed; list it under "watch" instead.

## 3. What exists already

Read `.claude/skills/*/SKILL.md`, `.claude/agents/*.md`, `tools/`, and CLAUDE.md. For each candidate:
is it already covered? Then check the other direction, for every skill and agent: did today's work make
it outdated (a renamed flag, a new file, a new rule, a step it lacks, an instruction that turned out wrong)?
An outdated skill is worse than none: list every one.

## 4. Decide the form

| The candidate is ... | Then it belongs in ... |
|---|---|
| a fact or rule that always holds | a CLAUDE.md line |
| an explanation, a decision with its reason, a result | `docs/` |
| a procedure with steps that are easy to forget | a skill (or a step added to an existing one) |
| a check a program can do exactly | a script in `tools/` (or a hook) |
| a task that reads a lot and returns little, or needs its own context | an agent |
| a one-off | nothing |

Prefer extending an existing skill, agent or script over a new one.

## 5. Report

Keep it short:

- **Update** (first): each outdated skill, agent or doc line: what is wrong, and the change.
- **Add**: each proposal: the form, its name, the evidence (both occurrences), what it would contain
  in two or three lines, and why that form.
- **Watch**: candidates seen once, to look for next time.
- If there is nothing in a section, leave it out; if there is nothing at all, say so in one line.

Then ask which proposals to carry out.
