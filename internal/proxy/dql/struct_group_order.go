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

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/agg"
	"github.com/milvus-io/milvus/internal/util/reduce/orderby"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Struct groups must be ranked on final values, including AVG after merging
// partial sums and counts. Positions here address the remapped result only.
type structGroupOrder struct {
	fields     []*orderby.OrderByField
	positions  []int
	projection *agg.AggregationFieldMap
	visible    int
}

func planStructGroupOrder(schema *schemapb.CollectionSchema, query *planpb.QueryPlanNode,
	outputs, groups, specs []string, aggregates []agg.AggregateBase,
) (*structGroupOrder, error) {
	columns := slices.Clone(outputs)
	keys := make([]int64, 0, len(groups))
	for _, name := range groups {
		pos := slices.Index(columns, name)
		if pos < 0 {
			pos = len(columns)
			columns = append(columns, name)
		}
		keys = append(keys, int64(pos))
	}
	projection, err := agg.NewAggregationFieldMap(columns, groups, aggregates)
	if err != nil {
		return nil, err
	}
	empty, err := agg.NewGroupAggReducer(query.GetGroupByFieldIds(), query.GetAggregates(), -1, schema).EmptyAggResult()
	if err != nil {
		return nil, err
	}
	result := &schemapb.CollectionSchema{}
	for i, name := range columns {
		indices := projection.IndexesAt(i)
		dt := empty.GetFieldDatas()[indices[0]].GetType()
		if len(indices) == 2 {
			dt = schemapb.DataType_Double // AVG
		}
		result.Fields = append(result.Fields, &schemapb.FieldSchema{FieldID: int64(i), Name: name, DataType: dt})
	}
	fields, err := orderby.ParseOrderByFields(specs, result)
	if err != nil {
		return nil, err
	}
	fields, err = orderby.AppendGroupByTieBreakers(fields, keys, result)
	if err != nil {
		return nil, err
	}
	positions := make([]int, len(fields))
	for i, f := range fields {
		positions[i] = int(f.FieldID)
	}
	return &structGroupOrder{fields: fields, positions: positions, projection: projection, visible: len(outputs)}, nil
}
