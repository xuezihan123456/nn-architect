# nn-architect Comprehensive Optimization Plan

Date: 2026-04-04

## 1. Project Understanding

`nn-architect` is a React + TypeScript visual editor for neural-network architecture prototyping. From the current code, the intended workflow is:

1. Drag layers or predefined blocks into a network.
2. Reorder layers and edit parameters.
3. Recalculate tensor shapes after each operation.
4. Switch between a list editor and a visual topology-style view.
5. Import/export the architecture as JSON.
6. Generate runnable PyTorch code from the current network.

The product already has several meaningful strengths:

- A clear domain focus instead of being a generic demo.
- Real shape propagation logic for many common layers.
- A polished visual style that differentiates the tool.
- Persistence and code export, which make the prototype useful beyond a toy UI.

## 2. Current State Assessment

### 2.1 What is working

- Production build succeeds.
- Existing Vitest suite passes.
- Core authored structure is coherent enough to infer intent quickly.
- Layer definitions, block templates, shape calculation, and code generation are already separated conceptually.

### 2.2 What is weak or inconsistent

- `README.md` is still a Vite starter README and does not describe the product.
- Application orchestration is concentrated in `src/App.tsx`, making change risk too high.
- Some user-facing text and comments are garbled due to encoding issues or source-history damage.
- The UI currently behaves like a linear editor, but the domain model partially supports DAG features (`edges`, `Split`, `Merge`, topological sorting, DAG code generation).
- Pan/zoom logic is duplicated instead of consistently abstracted.
- Verification is narrow: utilities are tested, but broader application behavior is not.
- Lint is currently failing, which means the codebase is not in a clean maintainable state even though it builds.

### 2.3 Risk summary

The project is not blocked by catastrophic runtime failure. The more important risk is quality drift:

- source readability is degraded
- architecture is accumulating ambiguity
- docs do not represent reality
- advanced features are only partially integrated

If left as-is, every future feature will become harder to implement safely.

## 3. Optimization Goals

This optimization pass should improve the project across five dimensions:

1. Correctness
2. Maintainability
3. UX clarity
4. Developer experience
5. Product communication

The goal is not feature sprawl. The goal is to convert the current prototype into a cleaner, more trustworthy, easier-to-extend foundation.

## 4. Prioritization Strategy

### Priority 0: Establish a trustworthy baseline

- Run build, lint, and tests.
- Record real failures before making changes.
- Use failures to define the first implementation slice.

Status at analysis time:

- Build: passing
- Tests: passing
- Lint: failing

### Priority 1: Restore code hygiene and source integrity

This includes:

- Fix lint violations.
- Normalize obviously broken or garbled user-facing strings where touched.
- Remove avoidable ambiguity or dead patterns in low-risk places.

Why first:

- Low-risk improvements
- Immediate quality gain
- Makes later refactors safer

### Priority 2: Repair product documentation

This includes:

- Rewrite `README.md` to describe the actual product.
- Update page metadata/title if necessary.
- Document current supported workflow and known limitations.

Why second:

- Cheap, high-signal improvement
- Prevents future confusion
- Aligns repo with reality

### Priority 3: Decompose high-risk orchestration seams

Primary target:

- `src/App.tsx`

Likely directions:

- extract network-edit actions into a dedicated hook or helper module
- separate persistence/import-export concerns
- isolate code-generation trigger logic
- reduce the amount of domain mutation logic embedded in the view component

Why third:

- This gives the best long-term maintainability gain
- It should be done after the baseline is clean enough to detect regressions

### Priority 4: Tighten UX behavior without broad feature expansion

Likely targets:

- improve parameter editing flow
- clarify empty states and labels
- make current supported model explicit if DAG editing is not actually available
- preserve the cyberpunk visual language while improving readability

### Priority 5: Expand verification and future readiness

Likely targets:

- add tests around code generation or orchestration helpers
- document unsupported or planned DAG behavior
- identify next-step roadmap items after this pass

## 5. Architectural Judgment

The most important architectural judgment is this:

The codebase currently contains two competing product shapes:

- a linear network editor
- a DAG-capable graph editor

The current UI clearly supports the former, while utilities partially support the latter.

This optimization pass should not attempt to finish a full DAG editor unless the implementation turns out to be very close already. That would broaden scope too much and risk destabilizing the project. Instead:

- stabilize the linear editor
- retain useful abstractions where harmless
- document DAG support as partial/incomplete when necessary

This is the most pragmatic route.

## 6. Subagent Execution Plan

The user requested subagent execution with `gpt-5.4` and `xhigh`. The subagent plan should respect overlap risk.

### Controller-owned work

The main agent should keep ownership of:

- diagnosis
- verification
- integration
- architecture decisions

### Subagent slices

After the baseline is clear, suitable slices are:

1. Documentation and product messaging
2. Lint-cleanup and low-risk code hygiene fixes
3. Targeted `App.tsx` decomposition and related refactor
4. Additional tests or utility hardening

### Constraint

This repository is not a git repository, so git-based worktree and commit workflows cannot be followed fully. Subagents therefore need carefully bounded file ownership rather than branch-based isolation.

## 7. Verification Strategy

Every implementation slice should be checked against:

- `npm run lint`
- `npm run build`
- `npx vitest run`

If a slice changes behavior, it should include targeted tests where practical. No completion claims should be made without rerunning the relevant verification commands.

## 8. Expected Deliverables From This Optimization Pass

At minimum, this pass should produce:

- a clean, passing baseline
- improved repository documentation
- reduced architectural pressure in the main application shell
- clearer product copy
- preserved or improved existing functionality

If time allows, it should also produce:

- better tests for non-trivial logic
- explicit handling of current DAG limitations

## 9. Immediate Next Actions

1. Fix the current lint failures.
2. Rewrite the repository documentation to match the product.
3. Refactor the main application orchestration into smaller seams.
4. Verify build, lint, and tests again.
5. Summarize remaining strategic improvements that were intentionally deferred.
