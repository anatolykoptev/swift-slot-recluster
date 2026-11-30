#!/usr/bin/env bash
# Curated guard mutants: every guard of SlotRecluster has a named mutant here, and the test suite must kill it.
#
# For each mutant the script copies the package to a scratch directory, applies one exact text substitution, builds
# the tests and runs them.
#   PASS = the build succeeds AND `swift test --skip-build` runs to the end with at least one failed test (killed).
#   FAIL = it does not compile, the run crashes, is signalled or times out (even if issues were logged), or the tests
#          pass (it survived). A mutant may name the test that must be among the failures.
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
  'while k <= x.count {'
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
  'let labels = try merge(split, unit: unit, units: units, cosine: settings.mergeCosine)' \
  'let labels = split'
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
mutant unit-min-length "$SRC" \
  'if seconds >= settings.minUnitSeconds {' \
  'if seconds >= 0 {'
mutant assemble-nearest-same-slot "$SRC" \
  'let near = units.indices.filter { units[$0].slot == span.slot }' \
  'let near = units.indices.filter { _ in true }'
mutant assemble-nearest-gap "$SRC" \
  '.min(by: { gap(units[$0], probe) < gap(units[$1], probe) })' \
  '.max(by: { gap(units[$0], probe) < gap(units[$1], probe) })'
mutant assemble-spare-shared "$SRC" \
  'let id = spare[span.slot] ?? spareBase + spare.count' \
  'let id = spareBase + spare.count'
mutant assemble-spare-base "$SRC" \
  'let spareBase = (labels.max() ?? -1) + 1' \
  'let spareBase = 0'
mutant argmax-tie-lower-index "$SRC" \
  'if best < 0 || s > bestScore {' \
  'if best < 0 || s >= bestScore {'
mutant embedding-count-excess "$SRC" \
  'guard got.count == part.count else {' \
  'guard got.count >= part.count else {' \
  anEmbedderThatAnswersWithTooManyVectorsIsAnError
mutant embedding-count-short "$SRC" \
  'guard got.count == part.count else { throw SplitError.embeddingCount(asked: part.count, got: got.count) }' \
  'guard got.count >= part.count else { return Outcome(segments: [], units: 0, saturated: false, speakers: 0) }' \
  anEmbedderThatAnswersWithTheWrongCountIsAnError
mutant embedding-validation-non-finite "$SRC" \
  'guard squares.isFinite, squares > 0 else' \
  'guard squares > 0 else'
mutant embedding-validation-length "$SRC" \
  'guard v.count == vectors[0].count else { throw SplitError.badEmbedding(index: i) }' \
  '_ = i'
mutant defaults-table "$SRC" \
  'maxClusters: Int = 8, mergeCosine: Float = 0.7' \
  'maxClusters: Int = 8, mergeCosine: Float = 0.65' \
  theDefaultsTableMatchesSettings
mutant plan-slot-count "$SRC" \
  'guard slotCount > 0 else' \
  'guard true else' \
  aSlotCountOfZeroOrLessIsRefused
mutant plan-slot-upper "$SRC" \
  'span.slot < slotCount else' \
  'span.slot <= slotCount else' \
  aSlotAboveTheLastIsRefused
mutant plan-slot-lower "$SRC" \
  'guard span.slot >= 0, ' \
  'guard true, ' \
  aNegativeSlotIsRefused
mutant plan-span-finite "$SRC" \
  'guard (span.end - span.start).isFinite, span.end' \
  'guard span.end' \
  nonFiniteEndpointsAreRefused
mutant plan-span-increasing "$SRC" \
  'guard (span.end - span.start).isFinite, span.end > span.start else' \
  'guard (span.end - span.start).isFinite, span.end >= span.start else' \
  emptyAndBackwardsSpansAreRefused
mutant plan-overlap "$SRC" \
  'where spans[after].start < spans[before].end {' \
  'where false {' \
  nestedAndOverlappingSpansOfOneSlotAreRefused
mutant plan-overlap-touching "$SRC" \
  'where spans[after].start < spans[before].end {' \
  'where spans[after].start <= spans[before].end {' \
  disjointSpansAreAcceptedInAnyOrder
mutant plan-piece-limit "$SRC" \
  'guard wanted <= Double(maxPieces - pieces) else' \
  'guard wanted <= 2 * Double(maxPieces - pieces) else' \
  moreThanTheMostPiecesIsRefused
mutant plan-setting-maxCosine "$SRC" \
  '("maxCosine", settings.maxCosine.isFinite && (-1...1).contains(settings.maxCosine))' \
  '("maxCosine", true)' \
  settingsOutsideTheirDomainAreRefusedBeforeEmbedding
mutant plan-setting-minClusterSeconds "$SRC" \
  '("minClusterSeconds", settings.minClusterSeconds.isFinite && settings.minClusterSeconds >= 0)' \
  '("minClusterSeconds", true)' \
  settingsOutsideTheirDomainAreRefusedBeforeEmbedding
mutant plan-setting-minClusterShare "$SRC" \
  '("minClusterShare", settings.minClusterShare.isFinite && (0...1).contains(settings.minClusterShare))' \
  '("minClusterShare", true)' \
  settingsOutsideTheirDomainAreRefusedBeforeEmbedding
mutant plan-setting-maxClusters "$SRC" \
  '("maxClusters", settings.maxClusters >= 1)' \
  '("maxClusters", true)' \
  settingsOutsideTheirDomainAreRefusedBeforeEmbedding
mutant plan-setting-mergeCosine "$SRC" \
  '("mergeCosine", settings.mergeCosine.isFinite && (-1...1).contains(settings.mergeCosine))' \
  '("mergeCosine", true)' \
  settingsOutsideTheirDomainAreRefusedBeforeEmbedding
mutant plan-setting-minUnitSeconds "$SRC" \
  '("minUnitSeconds", settings.minUnitSeconds.isFinite && settings.minUnitSeconds >= 0)' \
  '("minUnitSeconds", true)' \
  settingsOutsideTheirDomainAreRefusedBeforeEmbedding
mutant plan-setting-maxUnitSeconds "$SRC" \
  '("maxUnitSeconds", settings.maxUnitSeconds.isFinite && settings.maxUnitSeconds > 0)' \
  '("maxUnitSeconds", true)' \
  settingsOutsideTheirDomainAreRefusedBeforeEmbedding
mutant rows-zero-refused "$SRC" \
  'guard squares.isFinite, squares > 0 else' \
  'guard squares.isFinite, squares >= 0 else' \
  aZeroRowIsRefused
mutant rows-norm-in-double "$SRC" \
  'squares += Double(x) * Double(x)' \
  'squares += Double(x * x)' \
  extremeFiniteMagnitudesKeepTheirDirection
mutant merge-skips-cancelled-centroid "$SRC" \
  'guard let ca = centres[a], let cb = centres[b] else { continue }' \
  'let ca = centres[a] ?? [0, 0], cb = centres[b] ?? [0, 0]' \
  aCancelledClusterIsNeverMergedAway
mutant plan-piece-at-least-one "$SRC" \
  'let wanted = max(1, (seconds / settings.maxUnitSeconds).rounded(.up))' \
  'let wanted = (seconds / settings.maxUnitSeconds).rounded(.up)' \
  aSpanCountsAtLeastOnePieceAgainstTheBudget
mutant centroid-cancellation "$SRC" \
  'guard total > cancellation * weights.reduce(0, +) else' \
  'guard total > 0 else' \
  aCentroidThatCancelsOutIsAnErrorNotAZeroVector
mutant assemble-degenerate-error "$SRC" \
  'throw SplitError.degenerateCentroid' \
  'centroids[l] = []; continue' \
  aCentroidThatCancelsOutIsAnErrorNotAZeroVector
mutant plan-setting-batchSize "$SRC" \
  '("batchSize", settings.batchSize >= 1)' \
  '("batchSize", true)' \
  aBatchSizeBelowOneIsRefused
mutant defaults-table-batch-size "$SRC" \
  'batchSize: Int = 256' \
  'batchSize: Int = 128' \
  theDefaultsTableMatchesSettings
mutant batch-size-used "$SRC" \
  'let batch = settings.batchSize' \
  'let batch = 256' \
  batchSizeSetsTheRangesPerEmbedderCall
mutant cancel-before-embed "$SRC" \
  'try Task.checkCancellation() // checkpoint: before embed' \
  '_ = 0' \
  aRunCancelledBetweenBatchesAsksForNoMore
mutant cancel-after-embed "$SRC" \
  'try Task.checkCancellation() // checkpoint: after embed' \
  '_ = 0' \
  aRunCancelledDuringTheLastBatchStartsNoLaterStage
mutant cancel-cluster-slot "$SRC" \
  'try Task.checkCancellation() // checkpoint: slot' \
  '_ = 0' \
  aClusterStepInACancelledTaskThrows
mutant cancel-split-k "$SRC" \
  'try Task.checkCancellation() // checkpoint: split k' \
  '_ = 0' \
  aSplitInACancelledTaskThrows
mutant cancel-merge-round "$SRC" \
  'try Task.checkCancellation() // checkpoint: merge round' \
  '_ = 0' \
  aMergeStepInACancelledTaskThrows
mutant cancel-assemble-span "$SRC" \
  'try Task.checkCancellation() // checkpoint: span' \
  '_ = 0' \
  anAssembleStepInACancelledTaskThrows
mutant progress-embedded-cumulative "$SRC" \
  'try report(.embedding, vectors.count)' \
  'try report(.embedding, part.count)' \
  progressReportsEachStageInOrderAndEmbeddedCountsUp
mutant progress-planned "$SRC" \
  'try report(.planned, units.count)' \
  '_ = 0' \
  progressReportsEachStageInOrderAndEmbeddedCountsUp
mutant cancel-after-report "$SRC" \
  'if stage >= .clustering { try Task.checkCancellation() } // checkpoint: after report' \
  '_ = 0' \
  aRunCancelledAtAStageStartStartsNoWork
mutant cancel-before-return "$SRC" \
  'if stage >= .clustering { try Task.checkCancellation() } // checkpoint: after report' \
  'if stage >= .clustering && stage < .finished { try Task.checkCancellation() }' \
  aRunCancelledJustBeforeItReturnsReturnsNoResult
# ---------------------------------------------------------------------------------------------------------------------

SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/slot-mutants.XXXXXX")"
cleanup() { rm -rf -- "${SCRATCH:?}"; }
trap cleanup EXIT

# supervise <limit-seconds> <log> <command...>: runs the command in its own process group with its output in the log.
# On timeout the whole group and every descendant (the SwiftPM test helper starts its own group) get TERM, then KILL,
# before this returns (status 124), so a hung test executable or compiler child cannot outlive its mutant and run
# while the next one builds. Leftovers after a normal exit are killed too. Otherwise the command's exit status (128 + n for a signal).
cat > "$SCRATCH/supervise.pl" <<'PERL'
use strict; use warnings; use POSIX ":sys_wait_h";
my ($limit, $log, @cmd) = @ARGV;
open(STDOUT, ">", $log) or die "log: $!";
open(STDERR, ">&", \*STDOUT) or die "log: $!";
my $pid = fork();
die "fork: $!" unless defined $pid;
if ($pid == 0) { setpgrp(0, 0); exec { $cmd[0] } @cmd or die "exec: $!"; }
setpgrp($pid, $pid);   # also from the parent, so the group exists before any signal is sent
my $timed_out = 0;
my @tree;   # the command and all its descendants, whatever process group they moved to
sub descendants {
  my %kids;
  for (`ps -axo pid=,ppid=`) { my ($p, $pp) = split; push @{ $kids{$pp} }, $p if defined $pp; }
  my @all = ($_[0]); my @todo = ($_[0]);
  while (defined(my $n = shift @todo)) { for my $k (@{ $kids{$n} || [] }) { push @all, $k; push @todo, $k; } }
  return @all;
}
sub kill_all { my $sig = shift; kill $sig, -$pid; kill $sig, @tree; }
$SIG{ALRM} = sub {
  if (!$timed_out) { $timed_out = 1; @tree = descendants($pid); kill_all("TERM"); alarm 10; }
  else { kill_all("KILL"); }
};
alarm $limit;
my $r;
while (($r = waitpid($pid, 0)) < 0 && $!{EINTR}) { }
alarm 0;
my $status = $?;
@tree = (descendants($pid), @tree);
kill_all("KILL");   # stragglers of the group and of the tree, if any
exit 124 if $timed_out;
exit(($status & 127) ? 128 + ($status & 127) : $status >> 8);
PERL

run_limited() {
  local log="$1"; shift
  local status=0
  perl "$SCRATCH/supervise.pl" "$LIMIT" "$log" "$@" || status=$?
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

# test_completed_with_failures <log>: Swift Testing finished the run (its closing "Test run with N tests ... failed"
# line, "in N suites" only on newer toolchains, is printed only when every test ran to the end) and reported failed tests, and nothing crashed. A crash or
# signal after some issues were logged is not a kill: the run never completed.
test_completed_with_failures() {
  grep -Eq '^✘ Test run with [0-9]+ tests? (in [0-9]+ suites? )?failed after' "$1" || return 1
  ! grep -Eq 'Fatal error|unexpected signal|Illegal instruction|Segmentation fault|Bus error|Abort trap' "$1"
}

# test_failure_recorded <log> <test>: the named test itself has a failure record (an issue or a failed result),
# not merely a start or pass line that carries its name.
test_failure_recorded() { grep -Eq "^✘ Test ${2}\\(\\) (recorded an issue|failed after)" "$1"; }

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
   && ( cd "$base" && run_limited "$SCRATCH/baseline-test.log" swift test --skip-build ); then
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
    ( cd "$dir" && run_limited "$test_log" swift test --skip-build ) || status=$?
    if [ "$status" -eq 0 ]; then
      verdict="FAIL  survived (the tests still pass)"
    elif [ "$status" -eq 124 ]; then
      verdict="FAIL  timed out after ${LIMIT}s (not a failed test)"
    elif ! test_completed_with_failures "$test_log"; then
      verdict="FAIL  tests exited $status without a completed run of failed tests (crash or signal?)"
    elif [ -n "${EXPECTS[$i]}" ] && ! test_failure_recorded "$test_log" "${EXPECTS[$i]}"; then
      verdict="FAIL  killed, but not by ${EXPECTS[$i]}"
    else
      verdict="PASS  killed ($(grep -E '^✘ Test .* failed after' "$test_log" | grep -vc '^✘ Test run with' || true) failing tests)"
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
