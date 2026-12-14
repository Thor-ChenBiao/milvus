package agg

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func TestStructAggregationProjection(t *testing.T) {
	ok, op, path := MatchAggregationExpression("MAX(items[price])")
	require.True(t, ok)
	require.Equal(t, "max", op)
	require.Equal(t, "items[price]", path)
	for _, bad := range []string{"sum(items[])", "min(items[price][other])", "avg(items[price)"} {
		matched, _, _ := MatchAggregationExpression(bad)
		require.False(t, matched)
	}
	group := &schemapb.FieldSchema{FieldID: 101, Name: "items[name]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar}
	value := &schemapb.FieldSchema{FieldID: 102, Name: path, DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float}
	schema := &schemapb.CollectionSchema{StructArrayFields: []*schemapb.StructArrayFieldSchema{
		{Name: "items", Fields: []*schemapb.FieldSchema{group, value}},
	}}
	reducer := NewGroupAggReducer([]int64{101}, []*planpb.Aggregate{{Op: planpb.AggregateOp_max, FieldId: 102}}, -1, schema)
	empty, err := reducer.EmptyAggResult()
	require.NoError(t, err)
	require.Equal(t, schemapb.DataType_VarChar, empty.GetFieldDatas()[0].GetType())
	require.Equal(t, schemapb.DataType_Float, empty.GetFieldDatas()[1].GetType())
	require.NoError(t, reducer.validateAggregationResults([]*AggregationResult{empty}))
	require.Equal(t, schemapb.DataType_Array, group.GetDataType())
	require.Equal(t, schemapb.DataType_Array, ProjectionType(&schemapb.FieldSchema{Name: "array", DataType: schemapb.DataType_Array}))
}
