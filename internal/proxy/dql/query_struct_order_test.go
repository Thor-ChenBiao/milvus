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
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/agg"
	"github.com/milvus-io/milvus/internal/views/queryclient"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func newStructOrderTask(t *testing.T, group string, outputs, order []string, offset, limit int64) *QueryTask {
	t.Helper()
	schema := testSchemaWithStructArray()
	items := schema.StructArrayFields[0]
	items.Fields = append(items.Fields,
		&schemapb.FieldSchema{FieldID: 202, Name: "items[score]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float},
		&schemapb.FieldSchema{FieldID: 203, Name: "items[qty]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64})
	task := newQueryViewQueryTask(t, nil, offset+limit)
	task.ctx = t.Context()
	task.schema = mustNewSchemaInfo(schema)
	task.request.OutputFields = outputs
	task.queryParams = &queryParams{groupByFields: []string{group}, orderByFields: order, offset: offset, limit: limit}
	return task
}

func TestStructOrderProjectedKeys(t *testing.T) {
	const key = "items[tag]"
	for _, spec := range []string{key + ":asc", "sum(items[score]):desc", "count(*):desc"} {
		t.Run(spec, func(t *testing.T) {
			task := newStructOrderTask(t, key, []string{"count(*)"}, []string{spec}, 0, 2)
			require.NoError(t, task.createPlan(t.Context()))
			order := task.aggregateOrder
			require.NotNil(t, order)
			last := order.order[len(order.order)-1]
			require.Equal(t, key, last.FieldName)
			require.Equal(t, schemapb.DataType_VarChar, last.DataType)
			require.True(t, last.Ascending)
			require.Equal(t, schemapb.DataType_Array, task.schema.StructArrayFields[0].Fields[0].GetDataType())
			needsStable := spec == "sum(items[score]):desc"
			require.Equal(t, needsStable, order.shardKeys != nil)
			require.Equal(t, needsStable, agg.NeedsStableGroupMerge(task.GroupByFieldIds, task.Aggregates, task.schema.CollectionSchema))
		})
	}
}

func TestStructOrderHiddenMeasure(t *testing.T) {
	const metric = "max(items[score])"
	for _, off := range []int64{0, 1, 3, 4} {
		task := newStructOrderTask(t, "pk", []string{"pk"}, []string{metric + ":desc"}, off, 1)
		task.request.Expr = "element_filter(items, $[score] > 0.5)"
		require.NoError(t, task.createPlan(t.Context()))
		require.EqualValues(t, typeutil.Unlimited, task.Limit)
		require.Empty(t, task.GetOrderByFields())
		require.Len(t, task.Aggregates, 1)
		require.EqualValues(t, 202, task.Aggregates[0].GetFieldId())
		require.Equal(t, []string{"pk", metric}, task.aggregateOrder.fields)
		require.Equal(t, []int{1, 0}, task.aggregateOrder.positions)
		require.Equal(t, schemapb.DataType_Float, task.aggregateOrder.order[0].DataType)

		partial := func(ids []int64, scores []float32) *internalpb.RetrieveResults {
			values := &schemapb.FieldData{FieldId: 202, Type: schemapb.DataType_Float, Field: &schemapb.FieldData_Scalars{
				Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_FloatData{FloatData: &schemapb.FloatArray{Data: scores}}},
			}}
			return &internalpb.RetrieveResults{Status: merr.Success(), FieldsData: []*schemapb.FieldData{makeTestInt64Field(100, "pk", ids), values}}
		}
		// The second shard improves key 3. Key 2 wins the tie on the final score.
		result := &queryclient.LegacyQueryResult{Results: []*internalpb.RetrieveResults{
			partial([]int64{1, 3}, []float32{.6, .7}),
			partial([]int64{3, 2}, []float32{.9, .9}),
		}}
		task.viewQueryClient = &fakeLegacyViewQueryClient{legacy: &fakeLegacyQueryClient{queryResult: result}}
		require.NoError(t, task.Execute(t.Context()))
		require.NoError(t, task.PostExecute(t.Context()))
		fields := task.Result().GetFieldsData()
		require.Len(t, fields, 1)
		require.Equal(t, "pk", fields[0].GetFieldName())
		require.Equal(t, schemapb.DataType_Int64, fields[0].GetType())
		got := fields[0].GetScalars().GetLongData().GetData()
		if off >= 3 {
			require.Empty(t, got)
		} else {
			require.Equal(t, []int64{2 + off}, got)
		}
	}
}

func TestStructOrderMergedAverage(t *testing.T) {
	const metric = "avg(items[qty])"
	task := newStructOrderTask(t, "pk", []string{metric}, []string{metric + ":desc"}, 0, 1)
	require.NoError(t, task.createPlan(t.Context()))
	pipeline, err := task.resultPipeline(nil)
	require.NoError(t, err)
	partial := func(keys, sums, counts []int64) *internalpb.RetrieveResults {
		return &internalpb.RetrieveResults{FieldsData: []*schemapb.FieldData{
			makeTestInt64Field(100, "pk", keys), makeTestInt64Field(203, "sum", sums), makeTestInt64Field(203, "count", counts),
		}}
	}
	// 8/1 outranks 80/11, even though averaging the two shard means would reverse the order.
	out, err := pipeline.Execute(t.Context(), []*internalpb.RetrieveResults{
		partial([]int64{1, 2}, []int64{40, 8}, []int64{10, 1}), partial([]int64{1}, []int64{40}, []int64{1}),
	})
	require.NoError(t, err)
	require.Equal(t, []float64{8}, out.GetFieldsData()[0].GetScalars().GetDoubleData().GetData())
}

func TestStructOrderNullMeasure(t *testing.T) {
	const metric = "max(items[qty])"
	task := newStructOrderTask(t, "pk", []string{"pk", metric}, []string{metric + ":desc:nulls_last"}, 1, 1)
	task.schema.StructArrayFields[0].Fields[2].ElementNullable = true
	require.NoError(t, task.createPlan(t.Context()))
	values := makeTestInt64Field(203, "max", []int64{0, 7})
	typeutil.SetFieldDataValidData(values, []bool{false, true})
	pipeline, err := task.resultPipeline(nil)
	require.NoError(t, err)
	out, err := pipeline.Execute(t.Context(), []*internalpb.RetrieveResults{{FieldsData: []*schemapb.FieldData{
		makeTestInt64Field(100, "pk", []int64{1, 2}), values,
	}}})
	require.NoError(t, err)
	require.Equal(t, []int64{1}, out.GetFieldsData()[0].GetScalars().GetLongData().GetData())
	require.Equal(t, []bool{false}, typeutil.GetFieldDataValidData(out.GetFieldsData()[1]))
}

func TestStructOrderValidatesHiddenFields(t *testing.T) {
	for _, tc := range []struct{ output, order, message string }{
		{"max(items[score])", "sum(val):desc", "cannot aggregate parent field"},
		{"max(val)", "sum(items[score]):desc", "cannot aggregate parent field"},
		{"count(*)", "max(items[score]):desc", "requires an element filter"},
		{"max(items[score])", "max(other[score]):desc", "cannot aggregate elements from both"},
	} {
		task := newStructOrderTask(t, "pk", []string{tc.output}, []string{tc.order}, 0, 1)
		schema := task.schema.CollectionSchema
		schema.StructArrayFields = append(schema.StructArrayFields, &schemapb.StructArrayFieldSchema{
			FieldID: 300, Name: "other", Fields: []*schemapb.FieldSchema{
				{FieldID: 301, Name: "other[score]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float},
			},
		})
		task.schema = mustNewSchemaInfo(schema)
		require.ErrorContains(t, task.createPlan(t.Context()), tc.message)
	}
}

func TestStructExtremaPlan(t *testing.T) {
	const maxScore = "max(items[score])"
	for _, tc := range []struct {
		name, group, metric, direction, tie string
		want                                int64
	}{
		{"max", "pk", maxScore, "desc", "", 2520},
		{"min", "pk", "min(items[score])", "asc", "pk:asc", 2520},
		{"descending key", "pk", maxScore, "desc", "pk:desc", 0},
		{"max ascending", "pk", maxScore, "asc", "", 0},
		{"min descending", "pk", "min(items[score])", "desc", "", 0},
		{"sum", "pk", "sum(items[score])", "desc", "", 0},
		{"avg", "pk", "avg(items[score])", "desc", "", 0},
		{"count", "pk", "count(items[score])", "desc", "", 0},
		{"integer value", "pk", "max(items[qty])", "desc", "", 0},
		{"non-primary group", "val", maxScore, "desc", "", 0},
		{"child group", "items[tag]", maxScore, "desc", "", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			order := []string{tc.metric + ":" + tc.direction}
			if tc.tie != "" {
				order = append(order, tc.tie)
			}
			task := newStructOrderTask(t, tc.group, []string{tc.group, tc.metric}, order, 2499, 21)
			require.NoError(t, task.createPlan(t.Context()))
			require.EqualValues(t, typeutil.Unlimited, task.Limit)
			task.plan.GetQuery().Limit = task.Limit
			wire, _, err := MarshalPlanWithMembershipFilterSizeLimit(task.plan, 0)
			require.NoError(t, err)
			var plan planpb.PlanNode
			require.NoError(t, proto.Unmarshal(wire, &plan))
			q := plan.GetQuery()
			require.EqualValues(t, typeutil.Unlimited, q.GetLimit())
			require.Empty(t, q.GetOrderByFields())
			require.NotEmpty(t, q.GetAggregates())
			for _, op := range q.GetAggregates() {
				require.Equal(t, tc.want, op.GetExtremaTopk())
			}
		})
	}
}

func TestStructExtremaEligibility(t *testing.T) {
	const metric = "max(items[score])"
	for _, tc := range []struct {
		name   string
		change func(*QueryTask)
		want   int64
	}{
		{"hidden measure", func(*QueryTask) {}, 21},
		{"unlimited", func(task *QueryTask) { task.queryParams.limit = typeutil.Unlimited }, 0},
		{"nullable element", func(task *QueryTask) { task.schema.StructArrayFields[0].Fields[1].ElementNullable = true }, 0},
		{"nullable array", func(task *QueryTask) { task.schema.StructArrayFields[0].Fields[1].Nullable = true }, 0},
		{"multiple aggregates", func(task *QueryTask) { task.request.OutputFields = []string{"pk", "min(items[score])"} }, 0},
		{"scalar", func(task *QueryTask) {
			task.schema.Fields[1].DataType = schemapb.DataType_Float
			task.queryParams.orderByFields = []string{"max(val):desc"}
		}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			task := newStructOrderTask(t, "pk", []string{"pk"}, []string{metric + ":desc"}, 0, 21)
			tc.change(task)
			require.NoError(t, task.createPlan(t.Context()))
			require.NotEmpty(t, task.Aggregates)
			for _, op := range task.Aggregates {
				require.Equal(t, tc.want, op.GetExtremaTopk())
			}
		})
	}
}
