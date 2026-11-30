#!/usr/bin/env bash
# Curated guard mutants: every guard of SlotRecluster has a named mutant here, and the test suite must kill it.
#
# For each mutant the script copies the package to a scratch directory, applies one exact text substitution, builds
# the tests and runs them.
#   PASS = the build succeeds AND `swift test` fails with at least one failed test (the mutant is killed).
#   FAIL = it does not compile, it crashes or times out instead of failing a test, or the tests pass (it survived).
# An anchor that is not found exactly once is an error, so a refactor cannot turn a mutant into a silent no-op.
# A baseline run with no mutant must pass first. Exit status is non-zero if the baseline or any mutant FAILs.
#
# Usage: scripts/mutants.sh [mutant-name ...]   (no names = all). Adding a guard means adding its mutant below.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC=Sources/SlotRecluster/SlotRecluster.swift
LIMIT="${MUTANT_TIMEOUT_SECONDS:-900}"   # per build or test run; a mutant that hangs is not a kill

NAMES=() FILES=() ANCHORS=() REPLACEMENTS=() EXPECTS=()

# mutant <name> <file> <anchor> <replacement> [<test that must be among the failures>]
mutant() {
  NAMES+=("$1"); FILES+=("$2"); ANCHORS+=("$3"); REPLACEMENTS+=("$4"); EXPECTS+=("${5:-}")
}

# --- the table -------------------------------------------------------------------------------------------------------
mutant distinct "$SRC" \
  'guard distinct else { break }' \
  '_ = distinct'
mutant split-size "$SRC" \
  'guard secs.allSatisfy({ $0 >= settings.minClusterSeconds && $0 >= settings.minClusterShare * total }) else { break }' \
  'guard secs.allSatisfy({ $0 >= settings.minClusterShare * total }) else { break }'
mutant split-share "$SRC" \
  'guard secs.allSatisfy({ $0 >= settings.minClusterSeconds && $0 >= settings.minClusterShare * total }) else { break }' \
  'guard secs.allSatisfy({ $0 >= settings.minClusterSeconds }) else { break }'
mutant split-max-clusters "$SRC" \
  'while k <= min(settings.maxClusters, x.count) {' \
  'while k <= min(settings.maxClusters, x.count), k <= 4 {'
mutant saturation-gate "$SRC" \
  'if saturated {' \
  'if true {'
mutant saturation-threshold "$SRC" \
  'let saturated = inUse >= slotCount' \
  'let saturated = inUse >= slotCount - 1'
mutant saturation-in-use-seconds "$SRC" \
  'return seconds >= settings.minClusterSeconds && seconds >= settings.minClusterShare * total' \
  'return seconds >= settings.minClusterShare * total'
mutant saturation-in-use-share "$SRC" \
  'return seconds >= settings.minClusterSeconds && seconds >= settings.minClusterShare * total' \
  'return seconds >= settings.minClusterSeconds'
mutant merge-run "$SRC" \
  'return (merge(labels, unit: unit, units: units, cosine: settings.mergeCosine), saturated)' \
  'return (labels, saturated)'
mutant merge-threshold "$SRC" \
  'guard let best, let pair, best >= cosine else { break }' \
  'guard let best, let pair, best >= cosine - 0.5 else { break }'
mutant provenance-intersection "$SRC" \
  'if !left.isDisjoint(with: right) { continue }' \
  '_ = (left, right)'
mutant provenance-union "$SRC" \
  'union.formUnion(sourceSlots[pair.1, default: []])' \
  'union.formUnion([] as Set<Int>)'
mutant kmeans-convergence "$SRC" \
  'if round > 0 && assigned == labels { break }' \
  'if round > 0 || assigned == labels { break }'
mutant assemble-cut "$SRC" \
  'if last || labels[inside[k + 1]] != labels[i] {' \
  'if last || labels[inside[k + 1]] == labels[i] {'
mutant assemble-slot-filter "$SRC" \
  'units[$0].slot == span.slot && units[$0].start >= span.start' \
  'units[$0].slot != span.slot && units[$0].start >= span.start'
mutant embedding-count "$SRC" \
  'guard got.count == part.count else {' \
  'guard got.count >= part.count else {'
mutant embedding-validation-non-finite "$SRC" \
  ' || !v.allSatisfy(\.isFinite)' \
  ''
mutant embedding-validation-length "$SRC" \
  'v.count != vectors[0].count || ' \
  ''
mutant embedding-validation-empty "$SRC" \
  ' || v.isEmpty' \
  ''
mutant defaults-table "$SRC" \
  'maxClusters: Int = 8, mergeCosine: Float = 0.7' \
  'maxClusters: Int = 8, mergeCosine: Float = 0.65' \
  theDefaultsTableMatchesSettings
# ---------------------------------------------------------------------------------------------------------------------

SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/slot-mutants.XXXXXX")"
cleanup() { rm -rf -- "${SCRATCH:?}"; }
trap cleanup EXIT

# run_limited <log> <command...>: runs with a time limit, output to the log; returns the command's status, 124 on timeout.
run_limited() {
  local log="$1"; shift
  local status=0
  perl -e 'alarm shift; exec @ARGV or die "exec: $!"' "$LIMIT" "$@" >"$log" 2>&1 || status=$?
  if [ "$status" -eq 142 ]; then status=124; fi   # 128 + SIGALRM
  return "$status"
}

copy_package() {
  local dest="$1"
  mkdir -p "$dest"
  ( cd "$ROOT" && tar --exclude=./.build --exclude=./.git --exclude=./.swiftpm -cf - . ) | ( cd "$dest" && tar -xf - )
}

# apply <dir> <file> <anchor> <replacement>: exactly one occurrence is replaced, or the script stops.
apply() {
  local dir="$1" file="$2" anchor="$3" replacement="$4"
  [ -f "$dir/$file" ] || { echo "mutant file not found: $file" >&2; return 2; }
  ANCHOR="$anchor" REPLACEMENT="$replacement" perl -0777 -e '
    open(my $in, "<", $ARGV[0]) or die "open: $!";
    local $/; my $text = <$in>; close $in;
    my $a = $ENV{ANCHOR}; my $r = $ENV{REPLACEMENT};
    my $count = 0; my $at = 0;
    while (($at = index($text, $a, $at)) >= 0) { $count++; $at += length($a); }
    if ($count != 1) { print STDERR "anchor found $count times (need exactly 1): $a\n"; exit 3; }
    my $i = index($text, $a);
    substr($text, $i, length($a)) = $r;
    open(my $out, ">", $ARGV[0]) or die "write: $!";
    print $out $text; close $out;
  ' "$dir/$file"
}

# test_failed <log>: the log shows at least one failed test, not just a non-zero exit.
test_failed() { grep -Eq '✘ Test .* failed|✘ Test .* recorded an issue|Test run with .* failed' "$1"; }

SELECTED=("$@")
selected() {
  [ "${#SELECTED[@]}" -eq 0 ] && return 0
  local want
  for want in "${SELECTED[@]}"; do [ "$want" = "$1" ] && return 0; done
  return 1
}
for want in ${SELECTED[@]+"${SELECTED[@]}"}; do
  found=0
  for n in "${NAMES[@]}"; do [ "$n" = "$want" ] && found=1; done
  [ "$found" -eq 1 ] || { echo "unknown mutant: $want" >&2; exit 2; }
done

failures=0
SUMMARY=()

# --- baseline: the unmodified package must build and pass -----------------------------------------------------------
base="$SCRATCH/baseline"
copy_package "$base"
if ( cd "$base" && run_limited "$SCRATCH/baseline-build.log" swift build --build-tests ) \
   && ( cd "$base" && run_limited "$SCRATCH/baseline-test.log" swift test ); then
  echo "baseline                         OK    (build and tests pass)"
else
  echo "baseline                         FAIL  (the unmodified package must build and pass)"
  tail -n 40 "$SCRATCH/baseline-build.log" "$SCRATCH/baseline-test.log" 2>/dev/null || true
  exit 1
fi

# --- mutants --------------------------------------------------------------------------------------------------------
for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  selected "$name" || continue
  dir="$SCRATCH/m-$name"
  copy_package "$dir"
  if ! apply "$dir" "${FILES[$i]}" "${ANCHORS[$i]}" "${REPLACEMENTS[$i]}"; then
    printf '%-32s FAIL  anchor not found exactly once (the code was refactored; update the mutant)\n' "$name"
    failures=$((failures + 1)); SUMMARY+=("$name FAIL anchor")
    continue
  fi
  build_log="$SCRATCH/$name-build.log"; test_log="$SCRATCH/$name-test.log"
  verdict=""
  if ! ( cd "$dir" && run_limited "$build_log" swift build --build-tests ); then
    verdict="FAIL  does not compile (a mutant must build)"
  else
    status=0
    ( cd "$dir" && run_limited "$test_log" swift test ) || status=$?
    if [ "$status" -eq 0 ]; then
      verdict="FAIL  survived (the tests still pass)"
    elif [ "$status" -eq 124 ]; then
      verdict="FAIL  timed out after ${LIMIT}s (not a failed test)"
    elif ! test_failed "$test_log"; then
      verdict="FAIL  tests exited $status without a failed test (crash?)"
    elif [ -n "${EXPECTS[$i]}" ] && ! grep -q "${EXPECTS[$i]}" "$test_log"; then
      verdict="FAIL  killed, but not by ${EXPECTS[$i]}"
    else
      verdict="PASS  killed ($(grep -Ec '✘ Test .* failed' "$test_log" || true) failing tests)"
    fi
  fi
  printf '%-32s %s\n' "$name" "$verdict"
  case "$verdict" in
    FAIL*) failures=$((failures + 1)); sed 's/^/    | /' < <(tail -n 15 "$test_log" 2>/dev/null || tail -n 15 "$build_log") ;;
  esac
  rm -rf -- "${dir:?}"
done

if [ "$failures" -gt 0 ]; then
  echo "$failures mutant(s) FAILED"
  exit 1
fi
echo "all mutants killed"
