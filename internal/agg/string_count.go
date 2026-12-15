package agg

import (
	"hash/maphash"
	"runtime"
	"sync/atomic"

	"golang.org/x/sync/errgroup"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// Shards are private to a single grouped reduction. A key always goes to the
// same shard, including across successive Merge calls on a stream.
type stringCounts struct {
	shards  []map[string]partialCount
	seed    maphash.Seed
	nullKey *partialCount // Owned by shard zero. NULL is distinct from "".
	groups  atomic.Int64
}

type partialCount struct {
	value int64
	valid bool
}

type countColumns struct {
	keys                 []string
	values               []int64
	keyValid, valueValid []bool
	shardIDs             []byte
}

func (reducer *GroupAggReducer) useStringCounts(fields []*schemapb.FieldData) bool {
	return reducer.groupLimit == -1 && len(reducer.groupByFieldIds) == 1 &&
		len(reducer.aggregates) == 1 && reducer.aggregates[0].GetOp() == planpb.AggregateOp_count &&
		len(fields) == 2 && fields[0].GetType() == schemapb.DataType_VarChar && fields[1].GetType() == schemapb.DataType_Int64
}

func readCountColumns(fields []*schemapb.FieldData) (countColumns, error) {
	if len(fields) != 2 || fields[0].GetType() != schemapb.DataType_VarChar || fields[1].GetType() != schemapb.DataType_Int64 {
		return countColumns{}, merr.WrapErrServiceInternalMsg("expected string group key and int64 count")
	}
	keys := fields[0].GetScalars().GetStringData()
	values := fields[1].GetScalars().GetLongData()
	keyValid := typeutil.GetFieldDataValidData(fields[0])
	valueValid := typeutil.GetFieldDataValidData(fields[1])
	n := len(keys.GetData())
	if keys == nil || values == nil || len(values.GetData()) != n ||
		(len(keyValid) != 0 && len(keyValid) != n) || (len(valueValid) != 0 && len(valueValid) != n) {
		return countColumns{}, merr.WrapErrServiceInternalMsg("inconsistent string key and count columns")
	}
	return countColumns{keys: keys.Data, values: values.Data, keyValid: keyValid, valueValid: valueValid}, nil
}

func (counts *stringCounts) merge(results []*AggregationResult, maxGroups int64) error {
	inputs := make([]countColumns, len(results))
	var total, largest int
	for i, result := range results {
		cols, err := readCountColumns(result.GetFieldDatas())
		if err != nil {
			return err
		}
		inputs[i] = cols
		total += len(cols.keys)
		largest = max(largest, len(cols.keys))
	}
	if counts.shards == nil {
		// Keep small merges serial. Bound both per-query fanout and the
		// initial reservation when many partials contain the same keys.
		workers := min(4, runtime.GOMAXPROCS(0), max(1, total/(64<<10)))
		counts.shards = make([]map[string]partialCount, workers)
		hint := min(maxGroups, int64(total), 2*int64(largest)) / int64(workers)
		for i := range counts.shards {
			counts.shards[i] = make(map[string]partialCount, hint)
		}
		if workers > 1 {
			counts.seed = maphash.MakeSeed()
		}
	}
	if len(counts.shards) == 1 {
		return counts.mergeShard(0, inputs, maxGroups)
	}
	// One routing byte per input row. Shards still compare the full key.
	for i, cols := range inputs {
		ids := make([]byte, len(cols.keys))
		for j, key := range cols.keys {
			if len(cols.keyValid) == 0 || cols.keyValid[j] {
				ids[j] = byte(maphash.String(counts.seed, key) % uint64(len(counts.shards)))
			}
		}
		inputs[i].shardIDs = ids
	}
	var workers errgroup.Group
	for id := range counts.shards {
		workers.Go(func() error { return counts.mergeShard(id, inputs, maxGroups) })
	}
	return workers.Wait()
}

func (counts *stringCounts) mergeShard(id int, inputs []countColumns, maxGroups int64) error {
	groups := counts.shards[id]
	for _, cols := range inputs {
		for i, key := range cols.keys {
			if len(cols.shardIDs) != 0 && int(cols.shardIDs[i]) != id {
				continue
			}
			isNull := len(cols.keyValid) != 0 && !cols.keyValid[i]
			var current partialCount
			var found bool
			if !isNull {
				current, found = groups[key]
			} else if counts.nullKey != nil {
				current, found = *counts.nullKey, true
			}
			// The quota is global across shards. Count each new key once.
			if !found && counts.groups.Add(1) > maxGroups {
				return groupLimitError(maxGroups+1, maxGroups)
			}
			if len(cols.valueValid) == 0 || cols.valueValid[i] {
				current.value += cols.values[i]
				current.valid = true
			}
			if isNull {
				if !found {
					counts.nullKey = new(partialCount)
				}
				*counts.nullKey = current
			} else {
				groups[key] = current
			}
		}
	}
	return nil
}

func (counts *stringCounts) result(template []*schemapb.FieldData) []*schemapb.FieldData {
	n := counts.groups.Load()
	fields := typeutil.PrepareResultFieldData(template, n)
	keys := fields[0].GetScalars().GetStringData()
	values := fields[1].GetScalars().GetLongData()
	keyValid := make([]bool, 0, n)
	valueValid := make([]bool, 0, n)
	emit := func(key string, valid bool, count partialCount) {
		keys.Data = append(keys.Data, key)
		values.Data = append(values.Data, count.value)
		keyValid = append(keyValid, valid)
		valueValid = append(valueValid, count.valid)
	}
	for _, shard := range counts.shards {
		for key, value := range shard {
			emit(key, true, value)
		}
	}
	if counts.nullKey != nil {
		emit("", false, *counts.nullKey)
	}
	typeutil.SetFieldDataValidData(fields[0], keyValid)
	typeutil.SetFieldDataValidData(fields[1], valueValid)
	return fields
}
