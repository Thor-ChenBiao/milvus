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
	"context"
	"slices"
	"strings"

	"go.opentelemetry.io/otel/trace"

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
}

func parseAggregateOrderSpec(spec string) (name, op, arg string) {
	name, _, _ = strings.Cut(spec, ":")
	name = strings.TrimSpace(name)
	_, op, arg = agg.MatchAggregationExpression(name)
	return name, op, arg
}

// HasAggregateOrderBy lets REST defer the default projection to the query
// planner when the order_by_fields parameter contains an aggregate.
func HasAggregateOrderBy(order string) bool {
	for spec := range strings.SplitSeq(order, ",") {
		if _, op, _ := parseAggregateOrderSpec(spec); op != "" {
			return true
		}
	}
	return false
}

func planGroupedAggregateOrder(specs, output, groups []string, groupIDs []int64, hasAggregates bool, schema *schemaInfo) (*groupedAggregateOrder, error) {
	if len(specs) == 0 {
		return nil, nil
	}

	groupNames := typeutil.NewSet(groups...)
	var metrics []*schemapb.FieldSchema
	for _, spec := range specs {
		name, op, arg := parseAggregateOrderSpec(spec)
		if op == "" {
			switch {
			case len(groups) > 0 && !groupNames.Contain(name):
				return nil, merr.WrapErrParameterInvalidMsg("ORDER BY field '%s' is not valid: ORDER BY can only reference GROUP BY columns or aggregate results", name)
			case len(groups) == 0 && hasAggregates:
				return nil, merr.WrapErrParameterInvalidMsg("ORDER BY field '%s' is not valid: ORDER BY can only reference GROUP BY columns, and the query has no GROUP BY", name)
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
			inputType = field.GetDataType()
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
	}
	if len(metrics) == 0 {
		return nil, nil
	}
	order, err := orderby.ParseOrderByFields(specs, schema.CollectionSchema, metrics...)
	if err != nil {
		return nil, err
	}
	order, err = orderby.AppendGroupByTieBreakers(order, groupIDs, schema.CollectionSchema)
	if err != nil {
		return nil, err
	}

	// Clients derive the row count from the visible columns. Without an
	// explicit projection, return the group keys in declaration order.
	if len(output) == 0 {
		output = groups
	}
	plan := &groupedAggregateOrder{fields: slices.Clone(output), visible: len(output)}
	positions := make(map[string]int, len(output))
	for i, field := range output {
		plan.fields[i] = strings.TrimSpace(field)
		positions[agg.CanonicalExpression(plan.fields[i])] = i
	}
	// Parse every spec before removing duplicates. Once two rows tie on a
	// result column, comparing it again cannot break the tie.
	seen := make(map[int]bool)
	for _, key := range order {
		name := agg.CanonicalExpression(key.FieldName)
		pos, ok := positions[name]
		if !ok {
			pos = len(plan.fields)
			plan.fields = append(plan.fields, name)
			positions[name] = pos
		}
		if seen[pos] {
			continue
		}
		seen[pos] = true
		plan.order = append(plan.order, key)
		plan.positions = append(plan.positions, pos)
	}
	return plan, nil
}

// Only a single extremum with its best value first has a local witness.
// The same ascending key must resolve ties at every level.
func (o *groupedAggregateOrder) hintExtrema(schema *schemapb.CollectionSchema, q *planpb.QueryPlanNode, k int64) {
	if len(o.order) != 2 || !agg.CanBoundExtrema(schema, q.GroupByFieldIds, q.Aggregates, k) {
		return
	}
	metric, key := o.order[0], o.order[1]
	if metric.FieldID >= 0 || !key.Ascending || key.FieldID != q.GroupByFieldIds[0] {
		return
	}
	op := q.Aggregates[0]
	if (op.Op == planpb.AggregateOp_max && !metric.Ascending) || (op.Op == planpb.AggregateOp_min && metric.Ascending) {
		op.ExtremaTopk = k
	}
}

func (o *groupedAggregateOrder) pipeline(schema *schemapb.CollectionSchema, groupIDs []int64, aggregates []*planpb.Aggregate,
	outputMap *agg.AggregationFieldMap, limit, offset int64,
) *QueryPipeline {
	b := queryutil.NewPipelineBuilder("proxy-query-aggregate-order")
	b.Add(queryutil.OpReduceByGroups, in(), ch(chanReduced), newRawReduceByGroupsOperator(schema, groupIDs, aggregates))
	b.Add(queryutil.OpOrderByLimit, ch(chanReduced), out(), queryutil.NewLambdaOperator(queryutil.OpOrderByLimit,
		func(_ context.Context, _ trace.Span, inputs ...any) ([]any, error) {
			raw := inputs[0].(*internalpb.RetrieveResults)
			fields, err := o.selectPage(raw.GetFieldsData(), outputMap, limit, offset)
			if err != nil {
				return nil, err
			}
			return []any{&internalpb.RetrieveResults{FieldsData: fields}}, nil
		}))
	return &QueryPipeline{pipeline: b.Build(), schema: schema}
}

func (o *groupedAggregateOrder) selectPage(raw []*schemapb.FieldData, outputMap *agg.AggregationFieldMap, limit, offset int64) ([]*schemapb.FieldData, error) {
	// Compute each distinct sort key over all groups. A key can depend on
	// multiple states (AVG, variance) or be absent from the visible output.
	keys := make([]*schemapb.FieldData, len(o.positions))
	positions := make([]int, len(keys))
	for i, pos := range o.positions {
		key, err := outputMap.FinalizeAt(raw, pos)
		if err != nil {
			return nil, err
		}
		keys[i], positions[i] = key, i
	}
	indices, err := queryutil.SelectTopKRowIndices(&internalpb.RetrieveResults{FieldsData: keys}, o.order, positions, offset+limit)
	if err != nil {
		return nil, err
	}
	indices = indices[min(offset, int64(len(indices))):]
	rows := make([]int64, len(indices))
	for i, row := range indices {
		rows[i] = int64(row)
	}
	gather := func(src *schemapb.FieldData) *schemapb.FieldData {
		// Preparing even a zero-row column preserves the output type on empty pages.
		dst := typeutil.PrepareFieldData(src, int64(len(rows)), -1)
		typeutil.AppendFieldDataByColumn(dst, src, rows)
		return dst
	}

	// A projected sort key may be spelled differently from the first
	// visible occurrence. Bind it by physical slot, just like other outputs.
	sortKeys := make(map[int]*schemapb.FieldData)
	for i, pos := range o.positions {
		if pos < o.visible {
			sortKeys[outputMap.IndexAt(pos)] = keys[i]
		}
	}
	states := make([]*schemapb.FieldData, len(raw))
	return outputMap.Project(o.visible, func(i int) (*schemapb.FieldData, error) {
		if key := sortKeys[outputMap.IndexAt(i)]; key != nil {
			return gather(key), nil
		}
		for _, slot := range outputMap.IndexesAt(i) {
			states[slot] = gather(raw[slot])
		}
		return outputMap.FinalizeAt(states, i)
	})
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
