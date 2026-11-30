# Changelog

## [0.3.0](https://github.com/anatolykoptev/swift-slot-recluster/compare/v0.2.0...v0.3.0) (2026-11-30)


### Added

* cancellation, progress and Sendable types ([#23](https://github.com/anatolykoptev/swift-slot-recluster/issues/23)) ([3952fc1](https://github.com/anatolykoptev/swift-slot-recluster/commit/3952fc1948375e41f1f90f225e3b603e33c5e29b))

## [0.2.0](https://github.com/anatolykoptev/swift-slot-recluster/compare/v0.1.1...v0.2.0) (2026-11-30)


### ⚠ BREAKING CHANGES

* units(for:settings:) is replaced by plan(spans:slotCount:settings:) throws; SplitError gained cases.

### Fixed

* validate the timeline, settings and embeddings before planning ([#21](https://github.com/anatolykoptev/swift-slot-recluster/issues/21)) ([14c3e44](https://github.com/anatolykoptev/swift-slot-recluster/commit/14c3e44eebfbc842eed70a0c006ee27c9e8fb394))

## [0.1.1](https://github.com/anatolykoptev/swift-slot-recluster/compare/v0.1.0...v0.1.1) (2026-11-30)


### Fixed

* a merge never rejoins clusters split from the same slot; guard-level tests ([#16](https://github.com/anatolykoptev/swift-slot-recluster/issues/16)) ([75bbef1](https://github.com/anatolykoptev/swift-slot-recluster/commit/75bbef12622c558cb06e93fb976a1cddf0ae012c))

## 0.1.0 (2026-11-30)

### Added

* SlotRecluster 0.1.0, split the shared slots of an end-to-end diarizer by speaker embeddings ([#1](https://github.com/anatolykoptev/swift-slot-recluster/issues/1)) ([aade037](https://github.com/anatolykoptev/swift-slot-recluster/commit/aade0370617b02a037b3f62ed922901cf963305d))
