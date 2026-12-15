// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package dql

import (
	"slices"
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/agg"
	"github.com/milvus-io/milvus/internal/util/queryutil"
	"github.com/milvus-io/milvus/internal/util/reduce/orderby"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// groupedAggregateOrder addresses finalized result columns by position. AVG and
// variance depend on several physical state columns, and different aggregates
// can consume the same input field.
type groupedAggregateOrder struct {
	fields    []string // visible projection followed by hidden sort and tie-break keys
	visible   int
	order     []*orderby.OrderByField
	positions []int
	// For percentile queries, rank groups before rescanning the selected page.
	scalarOrderMap *agg.AggregationFieldMap
	// Shard replies share SourceID when their vchannels have the same leader.
	// Only floating-point rankings need a stable addition/variance merge order.
	shardKeys *typeutil.ConcurrentMap[*internalpb.RetrieveResults, string]
}

func canonicalGroupResult(name string) string {
	if ok, op, arg := agg.MatchAggregationExpression(name); ok {
		return op + "(" + arg + ")"
	}
	return name
}

func planGroupedAggregateOrder(specs, output, groups []string, groupIDs []int64, hasAggregates bool, schema *schemaInfo) (*groupedAggregateOrder, error) {
	if len(specs) == 0 || (len(groups) == 0 && !hasAggregates) {
		return nil, nil
	}

	var metrics []*schemapb.FieldSchema
	var needsStableMerge bool
	for _, spec := range specs {
		name, _, _ := strings.Cut(spec, ":")
		name = strings.TrimSpace(name)
		matched, op, arg := agg.MatchAggregationExpression(name)
		if !matched {
			if !slices.Contains(groups, name) {
				return nil, merr.WrapErrParameterInvalidMsg("ORDER BY field '%s' is not valid: ORDER BY can only reference GROUP BY columns or aggregate results", name)
			}
			continue
		}
		if len(groups) == 0 {
			return nil, merr.WrapErrParameterInvalidMsg("ORDER BY on aggregate expression '%s' requires GROUP BY", name)
		}
		inputType := schemapb.DataType_None
		if arg != "*" {
			field, err := schema.SchemaHelper.GetFieldFromName(arg)
			if err != nil {
				return nil, err
			}
			inputType = agg.ProjectionType(field)
		} else if op != "count" {
			return nil, merr.WrapErrParameterInvalidMsg("only count(*) accepts '*'")
		}
		dt, err := agg.ResultType(op, inputType)
		if err != nil {
			return nil, err
		}
		// The negative ID only distinguishes a metric from a physical group
		// key when appending implicit tie-breakers. It stays within the Proxy.
		metrics = append(metrics, &schemapb.FieldSchema{FieldID: -1, Name: name, DataType: dt})
		switch op {
		case "sum", "avg":
			needsStableMerge = needsStableMerge || inputType == schemapb.DataType_Float || inputType == schemapb.DataType_Double
		case "var_pop", "var_samp", "stddev_pop", "stddev_samp":
			needsStableMerge = true
		}
	}
	// A child key is scalar only after element projection. Use the same key
	// types for explicit sort keys and implicit tie-breakers.
	keys := schema.CollectionSchema
	if slices.ContainsFunc(groups, typeutil.IsStructSubField) {
		keys = &schemapb.CollectionSchema{Fields: make([]*schemapb.FieldSchema, 0, len(groupIDs))}
		for _, id := range groupIDs {
			field, err := schema.SchemaHelper.GetFieldFromID(id)
			if err != nil {
				return nil, err
			}
			keys.Fields = append(keys.Fields, agg.GroupKeyField(field))
		}
	} else if len(metrics) == 0 {
		return nil, nil
	}
	order, err := orderby.ParseOrderByFields(specs, keys, metrics...)
	if err != nil {
		return nil, err
	}
	order, err = orderby.AppendGroupByTieBreakers(order, groupIDs, keys)
	if err != nil {
		return nil, err
	}

	plan := &groupedAggregateOrder{fields: slices.Clone(output), visible: len(output), order: order}
	if needsStableMerge {
		plan.shardKeys = typeutil.NewConcurrentMap[*internalpb.RetrieveResults, string]()
	}
	positions := make(map[string]int, len(output)+len(order))
	for i, field := range output {
		plan.fields[i] = strings.TrimSpace(field)
		positions[canonicalGroupResult(plan.fields[i])] = i
	}
	for _, key := range order {
		name := canonicalGroupResult(key.FieldName)
		pos, ok := positions[name]
		if !ok {
			pos = len(plan.fields)
			plan.fields = append(plan.fields, name)
			positions[name] = pos
		}
		plan.positions = append(plan.positions, pos)
	}
	return plan, nil
}

// hintExtrema allows local pruning only when one segment can witness the
// winning value and the tie order is identical at every reduction level.
// The worker row limit stays unlimited, even when a worker ignores the hint.
func (o *groupedAggregateOrder) hintExtrema(q *planpb.QueryPlanNode, schema *typeutil.SchemaHelper, k int64) {
	if k <= 0 || len(q.GetGroupByFieldIds()) != 1 || len(q.GetAggregates()) != 1 || len(o.order) != 2 {
		return
	}
	metric, key := o.order[0], o.order[1]
	if metric.FieldID >= 0 || !key.Ascending || key.FieldID != q.GroupByFieldIds[0] {
		return
	}
	op := q.Aggregates[0]
	maxDesc := op.GetOp() == planpb.AggregateOp_max && !metric.Ascending
	minAsc := op.GetOp() == planpb.AggregateOp_min && metric.Ascending
	if !maxDesc && !minAsc {
		return
	}
	pk, err := schema.GetPrimaryKeyField()
	if err != nil || pk.GetFieldID() != key.FieldID || pk.GetDataType() != schemapb.DataType_Int64 {
		return
	}
	field, err := schema.GetFieldFromID(op.GetFieldId())
	if err != nil || field.GetDataType() != schemapb.DataType_Array || field.GetNullable() || field.GetElementNullable() {
		return
	}
	if typeutil.IsFloatingType(agg.ProjectionType(field)) {
		op.ExtremaTopk = k
	}
}

func (o *groupedAggregateOrder) pipeline(schema *schemapb.CollectionSchema, groupIDs []int64, aggregates []*planpb.Aggregate,
	outputMap *agg.AggregationFieldMap, limit, offset int64, rescan agg.PercentileRescan,
) *QueryPipeline {
	b := queryutil.NewPipelineBuilder("proxy-query-aggregate-order")
	if o.scalarOrderMap != nil {
		// The sort-only mapping returns columns in ORDER BY order.
		positions := make([]int, len(o.order))
		for i := range positions {
			positions[i] = i
		}
		b.Add(queryutil.OpReduceByGroups, in(), out(), newPercentileReduceOperator(
			schema, limit, offset, o.order, positions, groupIDs, aggregates, outputMap, o.scalarOrderMap, rescan))
		return &QueryPipeline{pipeline: b.Build(), schema: schema}
	}
	b.Add(queryutil.OpReduceByGroups, in(), ch(chanReduced), newReduceByGroupsOperator(schema, groupIDs, aggregates, outputMap))
	b.Add(queryutil.OpOrderByLimit, ch(chanReduced), ch(chanSorted), queryutil.NewOrderByLimitOperatorWithPositions(o.order, o.positions, offset+limit))
	b.Add(queryutil.OpSlice, ch(chanSorted), out(), queryutil.NewAggregateSliceOperator(limit, offset))
	return &QueryPipeline{pipeline: b.Build(), schema: schema}
}

func checkGroupedOrderOutputSize(fields []*schemapb.FieldData, maxSize int64) error {
	if maxSize <= 0 {
		return nil
	}
	calculator := queryutil.NewOrderedRowSizeCalculator(fields, nil, nil)
	var size int64
	for row := range queryutil.GetRowCount(&internalpb.RetrieveResults{FieldsData: fields}) {
		size += calculator.RowSize(int64(row))
		if size > maxSize {
			return merr.WrapErrParameterInvalidMsg("query results exceed the maxOutputSize Limit %d", maxSize)
		}
	}
	return nil
}
