package agg

import (
	"fmt"
	"hash/maphash"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func stringCountFields(keys []string, values []int64) []*schemapb.FieldData {
	return []*schemapb.FieldData{
		{FieldId: 1, FieldName: "category", Type: schemapb.DataType_VarChar, Field: &schemapb.FieldData_Scalars{
			Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: keys}}},
		}},
		{FieldName: "count(*)", Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{
			Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: values}}},
		}},
	}
}

func stringCountReducer(limit int64) *GroupAggReducer {
	return NewGroupAggReducer([]int64{1}, []*planpb.Aggregate{{Op: planpb.AggregateOp_count}}, limit, makeTestSchema())
}

func TestStringCountsMerge(t *testing.T) {
	a := stringCountFields([]string{"", "ignore", "a", "x", "unseen"}, []int64{1, 2, 8, 6, 15})
	typeutil.SetFieldDataValidData(a[0], []bool{true, false, true, true, true})
	typeutil.SetFieldDataValidData(a[1], []bool{true, true, true, true, false})
	b := stringCountFields([]string{"b", "x", "", "unseen", "only-null"}, []int64{8, 6, 4, 5, 18})
	typeutil.SetFieldDataValidData(b[0], []bool{true, true, false, true, true})
	typeutil.SetFieldDataValidData(b[1], []bool{true, true, true, true, false})
	parts := []*AggregationResult{NewAggregationResult(a, 100), NewAggregationResult(b, 200)}
	check := func(res *AggregationResult) {
		require.Equal(t, int64(300), res.GetAllRetrieveCount())
		fields := res.GetFieldDatas()
		require.Equal(t, "category", fields[0].GetFieldName())
		require.Equal(t, "count(*)", fields[1].GetFieldName())
		keys := fields[0].GetScalars().GetStringData().GetData()
		values := fields[1].GetScalars().GetLongData().GetData()
		valid := typeutil.GetFieldDataValidData(fields[0])
		available := typeutil.GetFieldDataValidData(fields[1])
		require.Len(t, keys, 7)
		require.Len(t, valid, len(keys))
		require.Len(t, available, len(keys))
		got := map[string]int64{}
		for i, key := range keys {
			if !valid[i] {
				key = "NULL"
			}
			require.Equal(t, key != "only-null", available[i])
			got[key] = values[i]
		}
		require.Equal(t, map[string]int64{"": 1, "NULL": 6, "a": 8, "b": 8, "x": 12, "unseen": 5, "only-null": 0}, got)
	}
	for _, limit := range []int64{-1, 20} {
		reducer := stringCountReducer(limit)
		require.Equal(t, limit == -1, reducer.useStringCounts(a))
		result, err := reducer.Reduce(t.Context(), parts)
		require.NoError(t, err)
		check(result)
	}
	require.Equal(t, []int64{1, 2, 8, 6, 15}, a[1].GetScalars().GetLongData().GetData())
}

func TestStringCountsLimitsAndValidation(t *testing.T) {
	var counts stringCounts
	merge := func(fields []*schemapb.FieldData, limit int64) error {
		return counts.merge([]*AggregationResult{NewAggregationResult(fields, 0)}, limit)
	}
	require.NoError(t, merge(stringCountFields([]string{"a", "b"}, []int64{1, 2}), 2))
	require.NoError(t, merge(stringCountFields([]string{"b"}, []int64{3}), 2))
	extra := stringCountFields([]string{"a"}, []int64{1})
	typeutil.SetFieldDataValidData(extra[0], []bool{false})
	require.ErrorContains(t, merge(extra, 2), "too many groups (3)")
	for _, fields := range [][]*schemapb.FieldData{
		nil,
		stringCountFields([]string{"bad"}, nil),
		{nil, nil},
	} {
		require.Error(t, merge(fields, 2))
	}
	for i := range 2 {
		bad := stringCountFields([]string{"a", "b"}, []int64{1, 2})
		typeutil.SetFieldDataValidData(bad[i], []bool{true})
		require.Error(t, merge(bad, 2))
	}
	require.False(t, makeGroupAggReducer().useStringCounts(extra))
}

func TestStringCountsAcrossShards(t *testing.T) {
	// Force parallel routing even on a single-core test runner.
	counts := &stringCounts{seed: maphash.MakeSeed(), shards: make([]countShard, 3)}
	for i := range counts.shards {
		counts.shards[i].sums = make(map[string]int64)
	}
	parts := make([]*AggregationResult, 4)
	for part := range parts {
		keys := make([]string, 1002)
		values := make([]int64, len(keys))
		valid := make([]bool, len(keys))
		for i := range keys {
			keys[i] = fmt.Sprintf("key%d", (i+part)%1000)
			values[i] = int64(part + 1)
			valid[i] = true
		}
		keys[1000] = ""
		valid[1001] = false
		fields := stringCountFields(keys, values)
		typeutil.SetFieldDataValidData(fields[0], valid)
		parts[part] = NewAggregationResult(fields, 1002)
	}
	require.NoError(t, counts.merge(parts[:2], 1002))
	require.NoError(t, counts.merge(parts[2:], 1002))
	fields := counts.result(parts[0].GetFieldDatas())
	require.Len(t, fields[0].GetScalars().GetStringData().GetData(), 1002)
	for _, v := range fields[1].GetScalars().GetLongData().GetData() {
		require.Equal(t, int64(10), v)
	}
	extra := NewAggregationResult(stringCountFields([]string{"new"}, []int64{1}), 1)
	require.ErrorContains(t, counts.merge([]*AggregationResult{extra}, 1002), "too many groups (1003)")
	require.Equal(t, int64(1002), counts.groups.Load())
	require.Len(t, counts.result(parts[0].GetFieldDatas())[0].GetScalars().GetStringData().GetData(), 1002)
}

func BenchmarkMergeStringCounts(b *testing.B) {
	for _, distinct := range []int{32, 65536} {
		keys := make([]string, distinct)
		counts := make([]int64, distinct)
		for i := range keys {
			keys[i] = fmt.Sprintf("key%08d", i)
			counts[i] = int64(i + 1)
		}
		parts := make([]*AggregationResult, 4)
		for i := range parts {
			parts[i] = NewAggregationResult(stringCountFields(keys, counts), int64(distinct))
		}
		b.Run(fmt.Sprint(distinct), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				result, err := stringCountReducer(-1).Reduce(b.Context(), parts)
				if err != nil || len(result.GetFieldDatas()[1].GetScalars().GetLongData().GetData()) != distinct {
					b.Fatal("invalid merge", err)
				}
			}
		})
	}
}
