package agg

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/testutils"
)

func extremaReducer(op planpb.AggregateOp, k int64) *GroupAggReducer {
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "group", DataType: schemapb.DataType_Int64},
		{FieldID: 101, Name: "value", DataType: schemapb.DataType_Double},
	}}
	return NewGroupAggReducer([]int64{100}, []*planpb.Aggregate{{Op: op, FieldId: 101, ExtremaTopk: k}}, -1, schema)
}

func extremaPartial(t testing.TB, r *GroupAggReducer, keys []int64, scores []float64) *PartialAggregationResult {
	t.Helper()
	partial, err := r.DecodePartial([]*schemapb.FieldData{
		testutils.NewInt64FieldDataWithValue("group", keys),
		testutils.NewDoubleFieldDataWithValue("value", scores),
	}, int64(len(keys)))
	require.NoError(t, err)
	return partial
}

func TestExtremaTopKMerge(t *testing.T) {
	for _, op := range []planpb.AggregateOp{planpb.AggregateOp_max, planpb.AggregateOp_min} {
		t.Run(op.String(), func(t *testing.T) {
			r := extremaReducer(op, 2)
			sign := 1.0
			if op == planpb.AggregateOp_min {
				sign = -1
			}
			// One old worker ignores the hint. Key 8 is eliminated, then re-enters.
			first := extremaPartial(t, r, []int64{3, 8, 4}, []float64{sign * 6, sign * 2, sign * 5})
			second := extremaPartial(t, r, []int64{8, 3}, []float64{sign * 7, sign * 7})
			third := extremaPartial(t, r, []int64{1, 3}, []float64{sign * 7, sign * 4})
			shard, err := r.Merge(t.Context(), []*PartialAggregationResult{first})
			require.NoError(t, err)
			require.Len(t, shard.fieldDatas[0].GetScalars().GetLongData().GetData(), 2)
			unchanged, err := r.Merge(t.Context(), []*PartialAggregationResult{shard})
			require.NoError(t, err)
			require.Same(t, shard.fieldDatas[0], unchanged.fieldDatas[0])
			buffer := r.NewBuffer()
			for _, p := range []*PartialAggregationResult{shard, second, {}, third} {
				require.NoError(t, buffer.Merge([]*PartialAggregationResult{p}))
				require.Len(t, buffer.extrema.groups, 2)
				require.Equal(t, 2, buffer.extrema.heap.Len())
			}
			out, err := buffer.Result()
			require.NoError(t, err)
			require.Equal(t, int64(7), out.allRetrieveCount)
			require.ElementsMatch(t, []int64{1, 3}, out.fieldDatas[0].GetScalars().GetLongData().GetData())
			require.Equal(t, []float64{sign * 7, sign * 7}, out.fieldDatas[1].GetScalars().GetDoubleData().GetData())
		})
	}
}

func TestExtremaTopKQuota(t *testing.T) {
	params := paramtable.Get()
	key := params.CommonCfg.GroupByMaxGroups.Key
	prev := params.CommonCfg.GroupByMaxGroups.GetValue()
	require.NoError(t, params.Save(key, "2"))
	t.Cleanup(func() { require.NoError(t, params.Save(key, prev)) })
	r := extremaReducer(planpb.AggregateOp_max, 2)
	inputs := []*PartialAggregationResult{
		extremaPartial(t, r, []int64{1, 2}, []float64{4, 1}),
		extremaPartial(t, r, []int64{3, 4}, []float64{3, 5}),
	}
	out, err := r.Merge(t.Context(), inputs)
	require.NoError(t, err)
	require.ElementsMatch(t, []int64{1, 4}, out.fieldDatas[0].GetScalars().GetLongData().GetData())
	for _, k := range []int64{0, 3} {
		_, err = extremaReducer(planpb.AggregateOp_max, k).Merge(t.Context(), inputs)
		require.ErrorContains(t, err, "too many groups")
	}
}

func TestExtremaTopKLayoutFallback(t *testing.T) {
	r := extremaReducer(planpb.AggregateOp_max, 2)
	for _, field := range r.schema.Fields {
		field.Nullable = true
		require.Nil(t, r.NewBuffer().extrema)
		field.Nullable = false
	}
	r.schema.Fields[0].DataType = schemapb.DataType_VarChar
	require.Nil(t, r.NewBuffer().extrema)
}

func BenchmarkExtremaTopKMerge(b *testing.B) {
	for _, groups := range []int{128, 80000} {
		for _, k := range []int64{0, 2520} {
			b.Run(fmt.Sprintf("groups=%d/k=%d", groups, k), func(b *testing.B) {
				r := extremaReducer(planpb.AggregateOp_max, k)
				var inputs []*PartialAggregationResult
				for part := 0; part < 40; part++ {
					n := min(groups, 2520)
					keys, vals := make([]int64, n), make([]float64, n)
					for i := range keys {
						keys[i] = int64((part*n + i) % groups)
						vals[i] = float64((i*191+part*331)%65536) / 65536
					}
					inputs = append(inputs, extremaPartial(b, r, keys, vals))
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					out, err := r.Merge(b.Context(), inputs)
					if err != nil || out.IsEmpty() {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
