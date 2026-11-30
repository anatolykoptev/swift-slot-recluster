# swift-slot-recluster: notes for agents

A Swift package with one library target, `SlotRecluster` (`Sources/SlotRecluster/SlotRecluster.swift`), and its
Swift Testing suite (`Tests/SlotReclusterTests`). Foundation and Accelerate only.

Commands: `swift build` and `swift test` (macOS; Accelerate is Apple-only, so CI runs on a macOS runner).

Rules that are easy to break:

- The package never loads a model, reads a file or touches the network. Embeddings come from the caller's
  `Embed` closure; tests use made-up vectors.
- Output must stay deterministic: no randomness, no iteration over a dictionary in an order that reaches the
  output.
- A default in `Settings` that comes from eDIAR says so in its doc comment; one that does not says what it was
  measured on. Keep docs/ALGORITHM.md's defaults table in step with `Settings.init`.
- Every rule has a test that fails when the rule is removed.
- Every guard has a named mutant in `scripts/mutants.sh`; a new guard adds its mutant, and CI (`mutants` job) fails
  if the tests do not kill it. If a refactor moves a mutant's anchor text, update the mutant, never delete it.
- This repository is public: no hostnames, local paths, account names or personal data in any tracked file.
- Commits use Conventional Commits; release-please builds the changelog and the tag. The git tag is the release
  (Swift Package Manager resolves tags), so there is no publish step.

Every document is indexed in [docs/INDEX.md](docs/INDEX.md).
