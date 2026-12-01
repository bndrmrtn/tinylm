package tokenizer

import (
	"regexp"
	"strings"
)

var preTokenPattern = regexp.MustCompile(
	` ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\p{L}\p{M}\p{N}\p{Z}\s]+|[\p{Z}\s]+`,
)

func PreTokenize(text string) []string {
	return preTokenPattern.FindAllString(text, -1)
}

type Pair struct {
	Left  TokenID
	Right TokenID
}

type Merge struct {
	Pair   Pair
	Result TokenID
}

type BPETokenizer struct {
	Vocabulary map[string]TokenID
	Tokens     []string
	Merges     []Merge
}

func CountPairs(sequences [][]TokenID) map[Pair]int {
	counts := make(map[Pair]int)

	for _, sequence := range sequences {
		for i := 0; i+1 < len(sequence); i++ {
			pair := Pair{
				Left:  sequence[i],
				Right: sequence[i+1],
			}

			counts[pair]++
		}
	}

	return counts
}

func MostFrequentPair(counts map[Pair]int) (Pair, int) {
	var best Pair
	maxCount := 0

	for pair, count := range counts {
		if count > maxCount ||
			(count == maxCount && count > 0 &&
				(pair.Left < best.Left ||
					(pair.Left == best.Left && pair.Right < best.Right))) {

			best = pair
			maxCount = count
		}
	}

	return best, maxCount
}

func MergePair(sequence []TokenID, pair Pair, result TokenID) []TokenID {
	merged := make([]TokenID, 0, len(sequence))

	for i := 0; i < len(sequence); i++ {
		if i+1 < len(sequence) &&
			sequence[i] == pair.Left &&
			sequence[i+1] == pair.Right {

			merged = append(merged, result)
			i++
		} else {
			merged = append(merged, sequence[i])
		}
	}

	return merged
}

func NewBPETokenizer() *BPETokenizer {
	t := &BPETokenizer{
		Vocabulary: make(map[string]TokenID),
	}

	t.register(TokenUNK, "<unk>")
	t.register(TokenBOS, "<bos>")
	t.register(TokenEOS, "<eos>")
	t.register(TokenUser, "<user>")
	t.register(TokenAssistant, "<assistant>")
	t.register(TokenSystem, "<system>")
	t.register(TokenPAD, "<pad>")
	t.register(TokenEOT, "<eot>")

	for i := range 256 {
		t.register(
			specialTokenCount+TokenID(i),
			string([]byte{byte(i)}),
		)
	}

	return t
}

func (t *BPETokenizer) register(id TokenID, text string) {
	if id != TokenID(len(t.Tokens)) {
		panic("Invalid token order")
	}

	if _, exists := t.Vocabulary[text]; exists {
		panic("Duplicate token: " + text)
	}

	t.AddToken(text)
}

func (t *BPETokenizer) AddToken(token string) TokenID {
	if id, exists := t.Vocabulary[token]; exists {
		return id
	}

	id := TokenID(len(t.Tokens))

	t.Tokens = append(t.Tokens, token)
	t.Vocabulary[token] = id

	return id
}

func (t *BPETokenizer) Size() int {
	return len(t.Tokens)
}

func (t *BPETokenizer) EncodeBytes(text string) []TokenID {
	output := make([]TokenID, len(text))

	for i := range len(text) {
		output[i] = specialTokenCount + TokenID(text[i])
	}

	return output
}

func (t *BPETokenizer) Learn(texts []string, vocabSize int) {
	var sequences [][]TokenID

	for _, text := range texts {
		for _, part := range PreTokenize(text) {
			sequences = append(sequences, t.encodePart(part))
		}
	}

	for t.Size() < vocabSize {
		counts := CountPairs(sequences)

		pair, count := MostFrequentPair(counts)

		if count < 2 {
			break
		}

		text := t.Tokens[pair.Left] + t.Tokens[pair.Right]
		id := t.AddToken(text)

		t.Merges = append(t.Merges, Merge{
			Pair:   pair,
			Result: id,
		})

		for i, sequence := range sequences {
			sequences[i] = MergePair(sequence, pair, id)
		}
	}
}

func (t *BPETokenizer) encodePart(text string) []TokenID {
	ids := t.EncodeBytes(text)

	for _, merge := range t.Merges {
		ids = MergePair(ids, merge.Pair, merge.Result)
	}

	return ids
}

func (t *BPETokenizer) Encode(text string) []TokenID {
	var result []TokenID

	for _, part := range PreTokenize(text) {
		result = append(result, t.encodePart(part)...)
	}

	return result
}

func (t *BPETokenizer) Decode(ids []TokenID) string {
	var result strings.Builder

	for _, id := range ids {
		if id < 0 || int(id) >= len(t.Tokens) {
			id = TokenUNK
		}

		result.WriteString(t.Tokens[id])
	}

	return result.String()
}
