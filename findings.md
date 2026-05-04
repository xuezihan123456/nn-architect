# Findings & Decisions

## Requirements
- Read the repository and determine what the project is doing.
- Optimize the project from multiple angles, not just a narrow bugfix.
- Use superpowers-oriented workflow.
- Perform sequential thinking 20 times.
- Write a detailed planning document using the `planning-with-files` pattern.
- Finish with subagent execution using `gpt-5.4` and `xhigh`.

## Research Findings
- The repository is a Vite + React 19 + TypeScript frontend application focused on neural-network architecture design.
- The core product loop is: add layers and templates, edit parameters, inspect tensor shapes, switch views, persist/import/export JSON, and generate PyTorch code.
- The initial codebase had three main quality issues: stale documentation, failing lint, and concentrated orchestration logic in `App.tsx`.
- The data model already included partial DAG concepts (`edges`, `Split`, `Merge`), but the current end-user workflow remains primarily linear.
- Build and tests passed early in the analysis phase, which showed the project was recoverable rather than fundamentally broken.
- A new `networkBuilder` utility layer now captures pure network-editing helpers and is covered by dedicated tests.
- App orchestration is now consolidated on `src/hooks/useNetworkDesigner.ts`.
- The redundant `src/hooks/useNetworkEditor.ts` hook has been removed.
- README and page metadata now reflect the real product rather than the Vite starter template.
- The most visible shell-level UI copy in the main app, palette, canvas, params panel, and code preview has been cleaned up.
- UI polish design is documented in `docs/superpowers/specs/2026-04-05-ui-polish-design.md`.
- Current UI state after the polish pass:
  - 用户可见界面文案与说明已切到中文
  - list 视图加入了拖拽插槽、节点让位和平滑落位
  - visual 视图升级为更具全息沙盘感的可读网络展示
- New pure UI helper modules now exist:
  - `src/utils/uiText.ts`
  - `src/utils/listDrag.ts`
- Additional tests now cover UI text and list drag calculations:
  - `src/utils/uiText.test.ts`
  - `src/utils/listDrag.test.ts`

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Prioritize stabilization before feature expansion | The project needed a trustworthy baseline before broader optimization |
| Use verification to drive scope | Fresh build/lint/test output exposed the real breakpoints quickly |
| Use `gpt-5.4` `xhigh` workers for bounded slices | The user explicitly requested high-effort subagent execution |
| Consolidate on `useNetworkDesigner` + `networkBuilder` | One canonical editing path is easier to maintain and document than parallel hooks |
| Keep DAG support as a documented partial capability | Full graph editing is not yet a complete end-user workflow |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| Repository has no `.git` directory | Continued with file-based planning and verification instead of git workflows |
| Stray `networkBuilder` test initially broke build | Implemented the missing utility module and aligned `shapeCalculator` call sites |
| Multiple overlapping editor abstractions emerged during subagent work | Resolved by consolidating on `useNetworkDesigner` and removing `useNetworkEditor` |

## Resources
- Project root: `D:\桌面\claude\nn-architect`
- Detailed plan: `docs/2026-04-04-comprehensive-optimization-plan.md`
- Canonical app shell: `src/App.tsx`
- Canonical editor hook: `src/hooks/useNetworkDesigner.ts`
- Network editing helpers: `src/utils/networkBuilder.ts`
- Shape engine: `src/utils/shapeCalculator.ts`

## Visual/Browser Findings
- No browser inspection was required for this pass.
