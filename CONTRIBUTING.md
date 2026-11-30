# Contributing

Open an issue before a large change. For a small one, send a pull request.

1. Keep a change to one concern.
2. Run `swift build` and `swift test` before pushing.
3. A new rule or setting needs a test that fails when it is removed, and a row in docs/ALGORITHM.md.
   A new guard also needs a named mutant in `scripts/mutants.sh` (an exact text substitution that breaks it); CI
   runs the script and fails when a mutant survives, does not compile, crashes the test run or has lost its anchor text.
   Run it locally with `scripts/mutants.sh [name ...]`. A weekly Muter run (`mutation.yml`) looks for the rest.
4. A change to a default needs the measurement behind it in the pull request: the recordings, the metric and
   the numbers before and after.
5. Use Conventional Commits (`feat:`, `fix:`, `docs:`); release-please reads them.
6. Do not add a dependency. The package is meant to build with nothing but the Swift toolchain.

Never put hostnames, local paths, account names or other personal data in a commit, an issue or a test fixture.
