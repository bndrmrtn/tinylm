package ngram

import "github.com/bndrmrtn/tinylm/internal/tokenizer"

type Context [3]tokenizer.TokenID

type NGram struct {
	Counts map[Context]map[tokenizer.TokenID]int
}

func NewNGram() *NGram {
	return &NGram{
		Counts: make(map[Context]map[tokenizer.TokenID]int),
	}
}

func (m *NGram) Train(ids []tokenizer.TokenID) {

	for i := 0; i+3 < len(ids); i++ {
		curr := Context{ids[i], ids[i+1], ids[i+2]}
		next := ids[i+3]

		if m.Counts[curr] == nil {
			m.Counts[curr] = make(map[tokenizer.TokenID]int)
		}

		m.Counts[curr][next]++
	}
}

func (m *NGram) Predict(context Context) map[tokenizer.TokenID]float64 {
	data, ok := m.Counts[context]
	if !ok {
		return nil
	}

	var (
		result = make(map[tokenizer.TokenID]float64)
		count  int
	)

	for _, value := range data {
		count += value
	}

	for key, value := range data {
		result[key] = float64(value) / float64(count)
	}

	return result
}

func (m *NGram) Generate(context Context) tokenizer.TokenID {
	data := m.Predict(context)
	var bestToken tokenizer.TokenID = -1

	for key, value := range data {
		if bestToken == -1 || value > data[bestToken] {
			bestToken = key
		}
	}

	if bestToken == -1 {
		return tokenizer.TokenEOS
	}

	return bestToken
}

func (m *NGram) GenerateSequence(context Context, limit int) []tokenizer.TokenID {
	tokens := []tokenizer.TokenID{}

	for range limit {
		next := m.Generate(context)
		tokens = append(tokens, next)
		if next == tokenizer.TokenEOS {
			break
		}

		context = Context{context[1], context[2], next}
	}

	return tokens
}

func (m *NGram) Complete(prompt []tokenizer.TokenID, limit int) []tokenizer.TokenID {
	if len(prompt) < 3 {
		return nil
	}

	tokens := []tokenizer.TokenID{}
	context := Context{prompt[0], prompt[1], prompt[2]}
	inx := 1

	for range limit {
		next := m.Generate(context)
		tokens = append(tokens, next)
		if next == tokenizer.TokenEOS {
			break
		}

		context = Context{prompt[inx], prompt[inx+1], prompt[inx+2]}
		prompt = append(prompt, next)
	}

	return tokens
}
