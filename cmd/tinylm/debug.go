package main

import (
	"fmt"
	"sort"
	"strings"

	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

func debugPrediction(
	t *tokenizer.BPETokenizer,
	selected tokenizer.TokenID,
	probabilities []float64,
) string {
	ids := make([]int, len(probabilities))

	for i := range ids {
		ids[i] = i
	}

	sort.SliceStable(ids, func(i, j int) bool {
		return probabilities[ids[i]] > probabilities[ids[j]]
	})

	var output strings.Builder

	fmt.Fprintf(&output, "Selected: %q | ",
		t.Decode([]tokenizer.TokenID{selected}),
	)

	for _, id := range ids[:min(5, len(ids))] {
		if probabilities[id] == 0 {
			break
		}

		fmt.Fprintf(&output, "%q: %.2f%%  ",
			t.Decode([]tokenizer.TokenID{tokenizer.TokenID(id)}),
			probabilities[id]*100,
		)
	}

	return output.String()
}