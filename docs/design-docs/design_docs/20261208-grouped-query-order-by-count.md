# MEP: Order grouped Query results by aggregate values

- **Created:** 2026-12-08
- **Status:** Draft
- **Component:** Proxy, QueryNode
- **Related issues:** [Grouped aggregate ordering](https://github.com/milvus-io/milvus/issues/56656) and [ORDER BY enhancements, goal 2](https://github.com/milvus-io/milvus/issues/50925)

## Summary

Allow a scalar Query to order groups by the final value of any supported aggregate, ascending or descending. This includes row counts, non-null field counts, sums, averages, minima, maxima, sample and population variance, and sample and population standard deviation. An explicit limit selects a page from this order. Omitting the limit returns all groups allowed by the existing aggregation and response-size limits.

## Motivation

A log explorer can already count matching events by severity or by a pair such as severity and instrumentation scope. To show the twenty most frequent pairs, the client currently has to download every pair and sort the counts. SearchBench Q67 illustrates this workload. Q54, Q55 and Q66 sort every qualifying group without a limit.

## Public interface

Send the following JSON to `POST /v2/vectordb/entities/query` to return the twenty most frequent severity/scope pairs matching either term.

```json
{
  "collectionName": "logs",
  "filter": "TEXT_MATCH(body, 'error') or TEXT_MATCH(body, 'failed')",
  "groupByFields": ["severity", "scope"],
  "outputFields": ["severity", "scope"],
  "orderByFields": ["count(*):desc", "severity:asc"],
  "limit": 20
}
```

This request returns the two group keys. Adding `"count(*)"` to `outputFields` also returns the count. When a grouped query orders by an aggregate and omits `outputFields` or supplies an empty list, the response contains the grouping keys in declaration order. An explicit `["*"]` remains invalid.

The Proxy validates every sort specification. When a sort column appears more than once, its first occurrence determines its priority, direction and null ordering. The existing group-key tie breaker appends unused grouping keys in declaration order, ascending with nulls last. At a fixed read timestamp, ties therefore yield stable page boundaries. A group with a null key counts all of its qualifying rows.

A latency dashboard can rank services by average latency and break ties using the number of non-null measurements.

```json
{
  "collectionName": "logs",
  "groupByFields": ["service"],
  "outputFields": ["service", "avg(latency_ms)"],
  "orderByFields": ["avg(latency_ms):desc:nulls_last", "count(latency_ms):desc"],
  "limit": 20
}
```

The response contains `service` and `avg(latency_ms)`. A null latency contributes to `count(*)` and is excluded from `count(latency_ms)`. The sort uses the finalized metric's type and validity, including an undefined sample variance for a group with a single non-null measurement. The supported expressions follow the scalar Query aggregate types and input-field rules.

To paginate, supply `offset` together with `limit`, following the existing Query API. The Proxy reads `offset` only when it receives a limit. Omitting both requests every group when `proxy.http.queryDefaultLimit` is unset (the default). A deployment that configures a positive HTTP default applies that page size to REST requests that omit `limit`. For grouped queries ordered by an aggregate, an explicit `limit` must be positive in both REST and gRPC.

The Go SDK accepts the same grouping and sort keys:

```go
option := milvusclient.NewQueryOption("logs").
    WithGroupByFields("service").
    WithOutputFields("service", "avg(latency_ms)").
    WithOrderByFields("avg(latency_ms):desc:nulls_last").
    WithLimit(20)
```

## Design details

The Proxy binds each grouped sort specification to a grouping key or a logical aggregate output. The planner includes unprojected sort aggregates in the physical request and keeps a separate mapping for the client projection. Bind by both aggregate function and input column so that `sum(latency_ms)`, `count(latency_ms)`, and `avg(latency_ms)` can coexist.

Consider two shards and a request for the largest group:

| Group | Shard 1 | Shard 2 | Final count |
| --- | ---: | ---: | ---: |
| A | 6 | 0 | 6 |
| B | 5 | 5 | 10 |
| C | 0 | 6 | 6 |

Each shard would discard B if it applied a local limit of one. For any ordering that references an aggregate, dispatch the ordinary grouped aggregation with every partial group eligible for merging. Suppress the user page bound and aggregate ordering in the segment, QueryNode and delegator execution plans. A streaming reducer must consume all upstream groups before emitting the first page by aggregate value. Existing intermediate group-count and memory limits continue to apply.

At the Proxy, merge partial states by the complete group key and finalize the sort metrics. For example, a service with one 1,000 ms request on shard A and nine zero-latency requests on shard B has a global average of 100 ms. It ranks below a service averaging 200 ms. Comparing shard averages or sorting by an intermediate sum produces a different answer. The existing aggregate finalizers also determine sample/population variance and standard deviation before comparison. Floating-point partial states are merged in arrival order, and the result of floating-point addition depends on that order. For example, adding the partial sums `1e16`, `1`, and `-1e16` yields 0 or 1 depending on the order. Groups whose floating-point SUM, AVG, variance or standard deviation is equal or nearly equal therefore have no guaranteed order across requests, and offset pagination over such an order can repeat or skip groups. Counts, integer sums, minima, maxima and group-key ordering are unaffected.

Finalize only the distinct sort keys across all groups, then select the page by row index. Gather the visible sort keys and the remaining physical states for those rows. Compute the remaining output metrics on the selected page. Equivalent scalar aggregates such as `avg(val)`, `AVG(val)` and `avg( val )` share physical state and result values. Each output retains its requested spelling after trimming outer whitespace. Input field names remain case-sensitive. The response preserves the requested order and repetitions in both `OutputFields` and `FieldsData`, including on an empty page.

The Proxy passes the chunks of the final reduce stream to the same group reducer it uses for batch results. Measure the projected output after timestamp formatting so the byte quota accounts for its returned string or extracted components. Group-key-only requests keep their existing execution path. The existing Query order strings and grouped aggregation protocol suffice for this final Proxy sort.

Only the Proxy compares finalized aggregate values, so a TIMESTAMPTZ minimum or maximum is a valid sort key. A TIMESTAMPTZ grouping key keeps its existing restriction. Percentile aggregates use a separate two-pass reduction; a request that combines them with an aggregate sort key is rejected.

## Test plan

- Distribute the A/B/C example across segments and shards. Verify that descending order with limit one returns B with count 10. Ascending order returns A before C under the default key tie breaker.
- Compare paginated results and the all-groups result against a reference computed from the input rows. Repeat with a projected and an unprojected count and assert identical group order and the exact requested response columns. Cover two grouping keys, null keys, explicit secondary sort direction, tied counts, an empty match, and a projection containing other aggregates.
- Check a nullable input whose field count ranks groups differently from the row count. Check unequal shard weights, null final metrics, and ordering by projected and unprojected metrics.
- Exercise each supported grouped Query reduction path. Verify that a group-count or output-size limit yields an error and that existing key-only ordering and its limit validation retain their behavior.

## References

- [Scalar Query ORDER BY design, section 10](https://github.com/milvus-io/milvus/blob/bf487276bcf4879f3f951c905221d77586e6bee4/docs/design-docs/design_docs/20260203-query-orderby.md#10-group-by--order-by-interaction)
- [REST Query parameter forwarding](https://github.com/milvus-io/milvus/blob/0432522fa493ae74615e3dc771addc1b9a44778d/internal/distributed/proxy/httpserver/handler_v2.go#L1676-L1688)
- [Distributed GROUP BY limit correctness](https://github.com/milvus-io/milvus/pull/54313)
- [SearchBench grouped queries](https://github.com/quickwit-oss/searchbench/blob/1c980fe76da93132c3010d974e5746df7d276b10/runs/hippo-20261105/duckdb-parquet/queries.sql#L116-L143)
