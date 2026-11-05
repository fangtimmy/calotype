# ADR 0005: Decoder Boundary and Profile Data

- Status: Accepted
- Date: 2026-11-05

## Context

Supporting many cameras and formats inside a single decoder, graph, or node set
creates camera-specific branches and makes each new format a core change.

## Decision

Input formats are handled behind a normalized decoder boundary.

- Detection uses content-based probes.
- Decoders report metadata and pixel-layout capabilities.
- Camera characterization lives in profile data.
- New formats add decoders or profile packs.
- A new camera model does not change the public API.

The concrete decoder implementation is replaceable. Decoder provider identity and
version are part of cache and reproducibility metadata.

## Consequences

Positive:

- Broad format support without contaminating the graph.
- Camera quirks remain localized.
- Decoder libraries can be evaluated or replaced on technical merit.
- Tests can validate behavior across camera families.

Negative:

- The normalized metadata model must cover several pixel layouts.
- Decoder quality differs and must be measured.
- Native decoder dependencies may affect packaging and licensing.

The first implementation may support only a subset of formats, but it must use
the general boundary.
