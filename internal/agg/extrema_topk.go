package agg

import (
	"math"
	"slices"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// CanBoundExtrema checks the physical layout shared by planning and reduction.
// Only the planner can prove the order, including its tie breaker.
func CanBoundExtrema(schema *schemapb.CollectionSchema, groups []int64, ops []*planpb.Aggregate, k int64) bool {
	if k <= 0 || len(groups) != 1 || len(ops) != 1 || k > paramtable.Get().CommonCfg.GroupByMaxGroups.GetAsInt64() {
		return false
	}
	op := ops[0]
	if op.GetOp() != planpb.AggregateOp_max && op.GetOp() != planpb.AggregateOp_min {
		return false
	}
	key := typeutil.GetFieldByID(schema, groups[0])
	value := typeutil.GetFieldByID(schema, op.GetFieldId())
	return key.GetDataType() == schemapb.DataType_Int64 && !key.GetNullable() &&
		typeutil.IsFloatingType(value.GetDataType()) && !value.GetNullable()
}

type extremeGroup struct {
	key   int64
	score float64
	index int
}

// Each group can win on one partial alone. Keep its best value and allow
// evicted groups to re-enter when a better contribution arrives.
type extremaTopK struct {
	limit   int64
	maximum bool
	groups  map[int64]*extremeGroup
	heap    typeutil.IndexedHeap[*extremeGroup]
}

func newExtremaTopK(op *planpb.Aggregate) *extremaTopK {
	b := &extremaTopK{
		limit:   op.GetExtremaTopk(),
		maximum: op.GetOp() == planpb.AggregateOp_max,
		groups:  make(map[int64]*extremeGroup),
	}
	b.heap = typeutil.NewIndexedHeap(b.worse, func(g *extremeGroup, i int) { g.index = i })
	return b
}

func (b *extremaTopK) worse(left, right *extremeGroup) bool {
	if left.score == right.score {
		return left.key > right.key
	}
	if b.maximum {
		return left.score < right.score
	}
	return left.score > right.score
}

func (b *extremaTopK) offer(key int64, score float64) {
	candidate := extremeGroup{key: key, score: score}
	full := int64(b.heap.Len()) == b.limit
	if full && !b.worse(b.heap.Peek(), &candidate) {
		return
	}
	if prev := b.groups[key]; prev != nil {
		if b.worse(prev, &candidate) {
			prev.score = score
			b.heap.Fix(prev.index)
		}
		return
	}
	if full {
		// Reuse the losing slot, even if every incoming group improves the cutoff.
		worst := b.heap.Peek()
		delete(b.groups, worst.key)
		worst.key, worst.score = key, score
		b.groups[key] = worst
		b.heap.Fix(worst.index)
		return
	}
	item := candidate
	b.groups[key] = &item
	b.heap.Push(&item)
}

func (b *extremaTopK) merge(fields []*schemapb.FieldData) error {
	if len(fields) != 2 || slices.Contains(typeutil.GetFieldDataValidData(fields[0]), false) ||
		slices.Contains(typeutil.GetFieldDataValidData(fields[1]), false) {
		return merr.WrapErrServiceInternalMsg("expected two non-null columns for ordered extrema")
	}
	keys := fields[0].GetScalars().GetLongData().GetData()
	values := fields[1].GetScalars()
	if fields[1].GetType() == schemapb.DataType_Float {
		return mergeExtrema(b, keys, values.GetFloatData().GetData())
	}
	return mergeExtrema(b, keys, values.GetDoubleData().GetData())
}

func mergeExtrema[T float32 | float64](b *extremaTopK, keys []int64, scores []T) error {
	if len(keys) != len(scores) {
		return merr.WrapErrServiceInternalMsg("ordered extrema have %d keys and %d scores", len(keys), len(scores))
	}
	for i, score := range scores {
		// Segment MIN/MAX ignores NaNs and emits the initial value for all-NaN groups.
		if math.IsNaN(float64(score)) {
			return merr.WrapErrServiceInternalMsg("invalid NaN in partial extremum")
		}
		b.offer(keys[i], float64(score))
	}
	return nil
}

func (b *extremaTopK) result(templates []*schemapb.FieldData, count int64) (*PartialAggregationResult, error) {
	fields := typeutil.PrepareResultFieldData(templates, int64(len(b.groups)))
	for _, g := range b.groups {
		if err := AssembleSingleValue(NewFieldValue(g.key), fields[0]); err != nil {
			return nil, err
		}
		var score any = g.score
		if fields[1].GetType() == schemapb.DataType_Float {
			score = float32(g.score)
		}
		if err := AssembleSingleValue(NewFieldValue(score), fields[1]); err != nil {
			return nil, err
		}
	}
	return newPartialAggregationResult(fields, count), nil
}
