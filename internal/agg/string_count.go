package agg

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// A single string key can use Go's exact key equality without allocating a
// Row and boxed FieldValues per partial. Keep NULL separate from the empty key.
type stringCounts struct {
	groups  map[string]partialCount
	nullKey *partialCount
}

type partialCount struct {
	value int64
	valid bool
}

func (reducer *GroupAggReducer) useStringCounts(fields []*schemapb.FieldData) bool {
	return reducer.groupLimit == -1 && len(reducer.groupByFieldIds) == 1 &&
		len(reducer.aggregates) == 1 && reducer.aggregates[0].GetOp() == planpb.AggregateOp_count &&
		len(fields) == 2 && fields[0].GetType() == schemapb.DataType_VarChar && fields[1].GetType() == schemapb.DataType_Int64
}

func (counts *stringCounts) size() int64 {
	n := int64(len(counts.groups))
	if counts.nullKey != nil {
		n++
	}
	return n
}

// Each row contributes a partial COUNT, which may be greater than one.
// Never drop a local group based on its rank before all partials are merged.
func (counts *stringCounts) merge(fields []*schemapb.FieldData, maxGroups int64) error {
	if len(fields) != 2 || fields[0].GetType() != schemapb.DataType_VarChar || fields[1].GetType() != schemapb.DataType_Int64 {
		return merr.WrapErrServiceInternalMsg("expected string group key and int64 count")
	}
	keys := fields[0].GetScalars().GetStringData()
	values := fields[1].GetScalars().GetLongData()
	keyValid := typeutil.GetFieldDataValidData(fields[0])
	valueValid := typeutil.GetFieldDataValidData(fields[1])
	n := len(keys.GetData())
	if keys == nil || values == nil || len(values.GetData()) != n ||
		(len(keyValid) != 0 && len(keyValid) != n) || (len(valueValid) != 0 && len(valueValid) != n) {
		return merr.WrapErrServiceInternalMsg("inconsistent string key and count columns")
	}
	if counts.groups == nil {
		counts.groups = make(map[string]partialCount, min(int64(n), maxGroups))
	}
	for i, key := range keys.Data {
		isNull := len(keyValid) != 0 && !keyValid[i]
		var current partialCount
		if !isNull {
			current = counts.groups[key]
		} else if counts.nullKey != nil {
			current = *counts.nullKey
		}
		if len(valueValid) == 0 || valueValid[i] {
			current.value += values.Data[i]
			current.valid = true
		}
		if isNull {
			if counts.nullKey == nil {
				counts.nullKey = new(partialCount)
			}
			*counts.nullKey = current
		} else {
			counts.groups[key] = current
		}
		if counts.size() > maxGroups {
			return groupLimitError(counts.size(), maxGroups)
		}
	}
	return nil
}

func (counts *stringCounts) result(template []*schemapb.FieldData) []*schemapb.FieldData {
	n := counts.size()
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
	for key, value := range counts.groups {
		emit(key, true, value)
	}
	if counts.nullKey != nil {
		emit("", false, *counts.nullKey)
	}
	typeutil.SetFieldDataValidData(fields[0], keyValid)
	typeutil.SetFieldDataValidData(fields[1], valueValid)
	return fields
}
