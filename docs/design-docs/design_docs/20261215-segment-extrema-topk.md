# Exact distributed Top-K for grouped extrema

A page ordered by the largest value per group needs at most
`K = offset + limit` distinct candidates from each producer. This bounds the
group state during reduction even when the same group occurs in many segments.

```sql
SELECT video_id, MAX(score)
FROM detections
GROUP BY video_id
ORDER BY MAX(score) DESC, video_id ASC
LIMIT 21 OFFSET 2499
```

Each segment scans all qualifying rows and retains at most 2,520 groups.
Every merge combines repeated keys and keeps the best 2,520 distinct groups.
Only the Proxy applies the offset, once.

## Correctness

Take the segment containing a group's global maximum. If K distinct groups
beat it there, all K still beat it globally. Their maxima can only improve,
and the same ascending group key breaks ties everywhere. The argument applies
recursively to any collection of segments and symmetrically to ascending minima.
A later contribution can bring a previously evicted key back into the result.

The planner emits the optional internal `Aggregate.extrema_topk` hint only for a
bounded page with one non-null INT64 key and a single non-null FLOAT or DOUBLE
measure, ordered by MAX descending or MIN ascending and then key ascending.
Additional aggregates require all contributions, even when they do not affect
ranking. For example, dropping a local loser can change its global COUNT.

## Execution and compatibility

Segcore uses the same initial values and comparisons as ordinary grouped
MIN/MAX, including for NaN inputs. Batch and stream reducers share an indexed
heap and a key lookup table. Both structures have O(K) entries. Each accepted
update costs O(log K). The bound covers aggregate state, not transport buffers.

The ordinary row limit remains unlimited. Older workers can ignore the hint
and return full partial results. A missing hint, unsupported layout or K above
the local group quota uses the existing aggregation path with its existing
limits. The final sort, output projection and response size checks stay in
the [grouped ordering pipeline](20261208-grouped-query-order-by-count.md).
No public API or storage changes are required.
