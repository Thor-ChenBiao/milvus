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
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/agg"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func TestStructOrderAfterMerge(t *testing.T) {
	label := &schemapb.FieldSchema{FieldID: 101, Name: "items[k]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar}
	value := &schemapb.FieldSchema{FieldID: 102, Name: "items[v]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float}
	schema := &schemapb.CollectionSchema{StructArrayFields: []*schemapb.StructArrayFieldSchema{
		{Name: "items", Fields: []*schemapb.FieldSchema{label, value}},
	}}
	aggs, err := agg.NewAggregate("avg", 102, "avg(items[v])", schemapb.DataType_Float)
	require.NoError(t, err)
	q := &planpb.QueryPlanNode{GroupByFieldIds: []int64{101}, Aggregates: agg.AggregatesToPB(aggs)}
	plan := func(key string) (*structGroupOrder, error) {
		return planStructGroupOrder(schema, q, []string{"avg(items[v])"}, []string{"items[k]"}, []string{key}, aggs)
	}
	order, err := plan("avg(items[v]):desc")
	require.NoError(t, err)
	require.Equal(t, 1, order.visible)
	require.Equal(t, []int{0, 1}, order.positions)
	require.Equal(t, schemapb.DataType_Double, order.fields[0].DataType)
	require.False(t, order.fields[0].Ascending)
	require.True(t, order.fields[1].Ascending)
	require.Equal(t, schemapb.DataType_VarChar, order.fields[1].DataType)
	order, err = plan("items[k]:desc")
	require.NoError(t, err)
	require.Equal(t, []int{1}, order.positions)
	_, err = plan("  ")
	require.Error(t, err)
	_, err = plan("items[v]:asc")
	require.Error(t, err)
}

func TestStructCountRanksMergedGroups(t *testing.T) {
	key := &schemapb.FieldSchema{FieldID: 101, Name: "items[k]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64}
	schema := &schemapb.CollectionSchema{StructArrayFields: []*schemapb.StructArrayFieldSchema{
		{Name: "items", Fields: []*schemapb.FieldSchema{key}},
	}}
	aggs, err := agg.NewAggregate("count", 0, "count(*)", schemapb.DataType_None)
	require.NoError(t, err)
	q := &planpb.QueryPlanNode{GroupByFieldIds: []int64{101}, Aggregates: agg.AggregatesToPB(aggs)}
	order, err := planStructGroupOrder(schema, q, []string{"items[k]", "count(*)"}, []string{"items[k]"}, []string{"count(*):desc"}, aggs)
	require.NoError(t, err)
	field := func(values ...int64) *schemapb.FieldData {
		return &schemapb.FieldData{Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
			Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: values}},
		}}}
	}
	// Key 3 wins globally despite ranking second in both partial results.
	for offset, want := range [][]int64{{3}, {1}, {2}, {}, {}} {
		pipeline := buildOrderedStructPipeline(schema, 1, int64(offset), q.GroupByFieldIds, q.Aggregates, order)
		result, err := pipeline.Execute(context.Background(), []*internalpb.RetrieveResults{
			{FieldsData: []*schemapb.FieldData{field(2, 3), field(9, 7)}},
			{FieldsData: []*schemapb.FieldData{field(1, 3), field(9, 7)}},
		})
		require.NoError(t, err)
		require.Len(t, result.GetFieldsData(), 2)
		require.Equal(t, "count(*)", result.GetFieldsData()[1].GetFieldName())
		require.NotNil(t, result.GetFieldsData()[1].GetScalars().GetLongData())
		require.Len(t, result.GetFieldsData()[1].GetScalars().GetLongData().GetData(), len(want))
		require.Equal(t, want, result.GetFieldsData()[0].GetScalars().GetLongData().GetData())
	}
}

func TestSegmentExtremumOrder(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Fields: []*schemapb.FieldSchema{{FieldID: 100, Name: "id", IsPrimaryKey: true, DataType: schemapb.DataType_Int64}},
		StructArrayFields: []*schemapb.StructArrayFieldSchema{{Name: "items", Fields: []*schemapb.FieldSchema{
			{FieldID: 101, Name: "items[v]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float},
		}}},
	}
	for _, tc := range []struct {
		op, direction string
		push          bool
	}{
		{"max", "desc", true}, {"min", "asc", true}, {"min", "desc", false}, {"max", "asc", false},
		{"avg", "desc", false}, {"sum", "desc", false}, {"count", "desc", false},
	} {
		expr := tc.op + "(items[v])"
		aggs, err := agg.NewAggregate(tc.op, 101, expr, schemapb.DataType_Float)
		require.NoError(t, err)
		q := &planpb.QueryPlanNode{GroupByFieldIds: []int64{100}, Aggregates: agg.AggregatesToPB(aggs),
			Predicates: &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{StructName: "items"}}}}
		order, err := planStructGroupOrder(schema, q, []string{expr, "id"}, []string{"id"}, []string{expr + ":" + tc.direction}, aggs)
		require.NoError(t, err)
		pushed := order.extremaOrder(schema, q)
		require.Equal(t, tc.push, len(pushed) > 0, expr)
		if tc.push {
			require.Equal(t, int64(101), pushed[0].GetFieldId())
			require.Equal(t, int64(100), pushed[1].GetFieldId())
			order.fields[1].Ascending = false
			require.Empty(t, order.extremaOrder(schema, q))
		}
	}
}

func TestScalarGroupOrderByCount(t *testing.T) {
	require.True(t, ordersByCountStar([]string{"count(*):desc", "category:asc"}))
	require.False(t, ordersByCountStar([]string{"category:desc", "count(value):asc"}))
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{Name: "category", FieldID: 101, DataType: schemapb.DataType_VarChar},
	}}
	aggs, err := agg.NewAggregate("count", 0, "count(*)", schemapb.DataType_None)
	require.NoError(t, err)
	q := &planpb.QueryPlanNode{GroupByFieldIds: []int64{101}, Aggregates: agg.AggregatesToPB(aggs)}
	order, err := planStructGroupOrder(schema, q, []string{"count(*)", "category"}, []string{"category"}, []string{"count(*):desc"}, aggs)
	require.NoError(t, err)
	require.Empty(t, order.extremaOrder(schema, q))
	partial := func(first string) *internalpb.RetrieveResults {
		return &internalpb.RetrieveResults{FieldsData: []*schemapb.FieldData{
			{Type: schemapb.DataType_VarChar, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: []string{first, "winner"}}}}}},
			{Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: []int64{8, 6}}}}}},
		}}
	}
	for i, key := range []string{"winner", "a", "b"} {
		p := buildOrderedStructPipeline(schema, 1, int64(i), q.GroupByFieldIds, q.Aggregates, order)
		r, err := p.Execute(t.Context(), []*internalpb.RetrieveResults{partial("b"), partial("a")})
		require.NoError(t, err)
		require.Equal(t, []string{key}, r.GetFieldsData()[1].GetScalars().GetStringData().GetData())
		require.Equal(t, []int64{12, 8, 8}[i], r.GetFieldsData()[0].GetScalars().GetLongData().GetData()[0])
	}
}

func TestValidateElementScope(t *testing.T) {
	child := func(name string, id int64) *schemapb.StructArrayFieldSchema {
		return &schemapb.StructArrayFieldSchema{Name: name, Fields: []*schemapb.FieldSchema{{FieldID: id, Name: name + "[v]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float}}}
	}
	schema := &schemapb.CollectionSchema{
		Fields:            []*schemapb.FieldSchema{{FieldID: 100, Name: "id"}, {FieldID: 101, Name: "duration"}},
		StructArrayFields: []*schemapb.StructArrayFieldSchema{child("items", 102), child("other", 103)},
	}
	schema.StructArrayFields[0].Fields = append(schema.StructArrayFields[0].Fields,
		&schemapb.FieldSchema{FieldID: 104, Name: "items[tags]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Array})
	for _, tc := range []struct {
		name    string
		key     int64
		fields  []int64
		filter  string
		invalid bool
	}{
		{"parent keys", 100, []int64{102}, "", false},
		{"ordinary aggregation", 100, []int64{101, 0}, "", false},
		{"child grouping", 102, []int64{0}, "", false},
		{"explicit element count", 100, []int64{102, 0}, "items", false},
		{"ambiguous count", 100, []int64{102, 0}, "", true},
		{"repeated parent measure", 102, []int64{101}, "", true},
		{"sibling arrays", 102, []int64{103}, "", true},
		{"nested array", 104, []int64{0}, "", true},
		{"wrong filter", 100, []int64{102}, "other", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			q := &planpb.QueryPlanNode{GroupByFieldIds: []int64{tc.key}}
			for _, id := range tc.fields {
				q.Aggregates = append(q.Aggregates, &planpb.Aggregate{Op: planpb.AggregateOp_count, FieldId: id})
			}
			if tc.filter != "" {
				q.Predicates = &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{StructName: tc.filter}}}
			}
			_, err := validateAggregateScope(schema, q)
			if tc.invalid {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
		})
	}
}
