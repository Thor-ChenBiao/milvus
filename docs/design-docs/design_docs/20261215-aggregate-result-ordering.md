# MEP: Order StructArray groups using the grouped query planner

- **Created:** 2026-12-15
- **Author(s):** @Thor-ChenBiao
- **Status:** Under Review
- **Component:** Proxy
- **Related Issues:** #56656
- **Released:** Unreleased

## Summary

Resolve nested keys and aggregate inputs as the scalar values produced by element projection. Use the existing grouped ordering pipeline for merging, ranking and pagination.

## Motivation

An order contains multiple items. Ranking orders by the price of their most expensive matching item requires the finalized price from every group. The storage column is an array.

## Public Interfaces

Group by `id` and order by `max(items[price]):desc`. The aggregate may be returned or used only as a sort key. A child grouping key such as `items[tag]` can also be ordered directly.

## Design Details

Both the reducer and the order planner use the projected group key type. This includes implicitly appended keys used to break ties. Numeric child measures participate in the same stable floating-point merge decisions as scalar inputs.

Validate the array scope after adding hidden measures. All selected children, including filter and sort inputs, must share a parent. A parent measure cannot be repeated per element. Workers return partial groups. The proxy orders finalized values, slices the page and removes hidden columns. A page beyond the last group keeps its typed columns.

## Compatibility, Deprecation, and Migration Plan

Upgrade query workers for element projection before enabling child expressions in the proxy. No file format or public API change.

## Test Plan

Cover explicit and implicit child keys, weighted averages, hidden fields crossing array boundaries, nullable results, repeated keys across shards, empty pages and scalar regressions.

## Rejected Alternatives

A separate sort pipeline would duplicate projection, quota checks and tie handling. Applying a worker page limit to partial sums or averages can discard a winner.

## References

[Grouped aggregate ordering](https://github.com/milvus-io/milvus/pull/56583) and [element projection](https://github.com/milvus-io/milvus/pull/56941).
