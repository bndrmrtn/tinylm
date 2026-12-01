package tokenizer

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestPreTokenize(t *testing.T) {
	tests := []struct {
		input    string
		expected []string
	}{
		{
			"your name is alex",
			[]string{"your", " name", " is", " alex"},
		},
		{
			"hello world!",
			[]string{"hello", " world", "!"},
		},
		{
			"I have 123 apples",
			[]string{"I", " have", " 123", " apples"},
		},
		{
			"console.log",
			[]string{"console", ".", "log"},
		},
		{
			"hello  world",
			[]string{"hello", "  ", "world"},
		},
		{
			"hello\nworld\t",
			[]string{"hello", "\n", "world", "\t"},
		},
		{
			"árvíztűrő tükörfúrógép",
			[]string{"árvíztűrő", " tükörfúrógép"},
		},
		{
			"hello 🔥",
			[]string{"hello", " 🔥"},
		},
		{
			"<eos>",
			[]string{"<", "eos", ">"},
		},
	}

	for _, test := range tests {
		t.Run(test.input, func(t *testing.T) {
			assert.Equal(t, test.expected, PreTokenize(test.input))
		})
	}

	assert.Empty(t, PreTokenize(""))
}

func TestBPETokenizerRoundTrip(t *testing.T) {
	bpe := NewBPETokenizer()

	bpe.Learn([]string{
		"hello world",
		"hello everyone",
		"hello there",
	}, 512)

	tests := []string{
		"hello world",
		"unknown words",
		"",
		"   ",
		"hello  world",
		"Hello\nWorld\t!",
		"Árvíztűrő tükörfúrógép",
		"你好世界",
		"Hello 🔥",
		"<bos><eos>",
		"console.log('hello')",
		"\x00\xff\xfe",
	}

	for _, text := range tests {
		t.Run(text, func(t *testing.T) {
			assert.Equal(t, text, bpe.Decode(bpe.Encode(text)))
		})
	}
}

func TestBPETokenizerInitialization(t *testing.T) {
	bpe := NewBPETokenizer()

	assert.Equal(t, int(specialTokenCount)+256, bpe.Size())
	assert.Empty(t, bpe.Merges)

	for id := TokenID(0); id < specialTokenCount; id++ {
		assert.Equal(t, id, bpe.Vocabulary[bpe.Tokens[id]])
	}

	for i := range 256 {
		id := specialTokenCount + TokenID(i)
		value := string([]byte{byte(i)})

		assert.Equal(t, value, bpe.Tokens[id])
		assert.Equal(t, id, bpe.Vocabulary[value])
	}
}

func TestCountPairs(t *testing.T) {
	counts := CountPairs([][]TokenID{
		{10, 11, 10, 11},
		{10, 11, 12},
	})

	assert.Equal(t, 3, counts[Pair{10, 11}])
	assert.Equal(t, 1, counts[Pair{11, 10}])
	assert.Equal(t, 1, counts[Pair{11, 12}])
	assert.Len(t, counts, 3)
}

func TestCountPairsEmpty(t *testing.T) {
	assert.Empty(t, CountPairs(nil))
	assert.Empty(t, CountPairs([][]TokenID{{}, {10}}))
}

func TestMostFrequentPair(t *testing.T) {
	counts := map[Pair]int{
		{10, 11}: 5,
		{11, 12}: 2,
		{12, 13}: 3,
	}

	pair, count := MostFrequentPair(counts)

	assert.Equal(t, Pair{10, 11}, pair)
	assert.Equal(t, 5, count)
}

func TestMostFrequentPairTie(t *testing.T) {
	counts := map[Pair]int{
		{12, 13}: 5,
		{10, 12}: 5,
		{10, 11}: 5,
	}

	for range 100 {
		pair, count := MostFrequentPair(counts)

		assert.Equal(t, Pair{10, 11}, pair)
		assert.Equal(t, 5, count)
	}
}

func TestMostFrequentPairEmpty(t *testing.T) {
	pair, count := MostFrequentPair(nil)

	assert.Equal(t, Pair{}, pair)
	assert.Zero(t, count)
}

func TestMergePair(t *testing.T) {
	result := MergePair(
		[]TokenID{10, 11, 12, 10, 11},
		Pair{10, 11},
		300,
	)

	assert.Equal(t, []TokenID{300, 12, 300}, result)
}

func TestMergePairOverlapping(t *testing.T) {
	result := MergePair(
		[]TokenID{10, 10, 10},
		Pair{10, 10},
		300,
	)

	assert.Equal(t, []TokenID{300, 10}, result)
}

func TestMergePairNoMatch(t *testing.T) {
	sequence := []TokenID{10, 12, 11}

	result := MergePair(sequence, Pair{10, 11}, 300)

	assert.Equal(t, sequence, result)
}

func TestBPETokenizerLearn(t *testing.T) {
	bpe := NewBPETokenizer()
	initialSize := bpe.Size()

	bpe.Learn([]string{
		"hello",
		"hello",
		"hello",
	}, 512)

	assert.Greater(t, bpe.Size(), initialSize)
	assert.NotEmpty(t, bpe.Merges)
	assert.LessOrEqual(t, bpe.Size(), 512)
	assert.Len(t, bpe.Encode("hello"), 1)
}

func TestBPETokenizerLearnEmpty(t *testing.T) {
	bpe := NewBPETokenizer()
	initialSize := bpe.Size()

	bpe.Learn(nil, 512)

	assert.Equal(t, initialSize, bpe.Size())
	assert.Empty(t, bpe.Merges)
}

func TestBPETokenizerVocabularyLimit(t *testing.T) {
	bpe := NewBPETokenizer()
	limit := bpe.Size() + 2

	bpe.Learn([]string{
		"hello world",
		"hello world",
		"hello world",
	}, limit)

	assert.Equal(t, limit, bpe.Size())
	assert.Len(t, bpe.Merges, 2)
}

func TestBPETokenizerWordBoundaries(t *testing.T) {
	bpe := NewBPETokenizer()
	text := "your name is alex"

	bpe.Learn([]string{text, text, text}, 512)

	ids := bpe.Encode(text)

	assert.Len(t, ids, 4)
	assert.Equal(t, text, bpe.Decode(ids))
	assert.NotContains(t, bpe.Vocabulary, text)

	expected := []string{"your", " name", " is", " alex"}

	for i, id := range ids {
		if i >= len(expected) {
			break
		}

		assert.Equal(t, expected[i], bpe.Tokens[id])
	}
}

func TestBPETokenizerDeterministic(t *testing.T) {
	texts := []string{
		"hello world",
		"hello there",
		"hello world",
		"hello there",
	}

	first := NewBPETokenizer()
	second := NewBPETokenizer()

	first.Learn(texts, 512)
	second.Learn(texts, 512)

	assert.Equal(t, first.Vocabulary, second.Vocabulary)
	assert.Equal(t, first.Tokens, second.Tokens)
	assert.Equal(t, first.Merges, second.Merges)
}

func TestBPETokenizerRepeatedLearn(t *testing.T) {
	texts := []string{
		"hello world",
		"hello world",
		"hello world",
	}

	incremental := NewBPETokenizer()
	incremental.Learn(texts, incremental.Size()+1)
	incremental.Learn(texts, 512)

	full := NewBPETokenizer()
	full.Learn(texts, 512)

	assert.Equal(t, full.Tokens, incremental.Tokens)
	assert.Equal(t, full.Merges, incremental.Merges)
	assert.Equal(t, full.Vocabulary, incremental.Vocabulary)
}

func TestBPETokenizerSpecialTokenInjection(t *testing.T) {
	bpe := NewBPETokenizer()

	text := "<unk><bos><eos><user><assistant><system><pad><eot>"

	bpe.Learn([]string{text, text, text}, 512)

	ids := bpe.Encode(text)

	for _, id := range ids {
		assert.False(t, id.IsSpecial())
	}

	assert.Equal(t, text, bpe.Decode(ids))
}

func TestBPETokenizerRegisterInvalidOrder(t *testing.T) {
	bpe := NewBPETokenizer()

	assert.Panics(t, func() {
		bpe.register(0, "test")
	})
}

func TestBPETokenizerRegisterDuplicate(t *testing.T) {
	bpe := NewBPETokenizer()

	assert.Panics(t, func() {
		bpe.register(TokenID(bpe.Size()), "a")
	})
}

func TestBPETokenizerAddDuplicate(t *testing.T) {
	bpe := NewBPETokenizer()
	size := bpe.Size()

	first := bpe.AddToken("hello")
	second := bpe.AddToken("hello")

	assert.Equal(t, first, second)
	assert.Equal(t, size+1, bpe.Size())
}

func TestBPETokenizerDecodeInvalidIDs(t *testing.T) {
	bpe := NewBPETokenizer()

	assert.Equal(t, "<unk>", bpe.Decode([]TokenID{-1}))
	assert.Equal(t, "<unk>", bpe.Decode([]TokenID{99999}))
}

func FuzzBPETokenizer(f *testing.F) {
	bpe := NewBPETokenizer()

	bpe.Learn([]string{
		"hello world",
		"hello there",
		"hello world",
	}, 512)

	f.Add("hello world")
	f.Add("你好🔥")
	f.Add("<system>")
	f.Add("")
	f.Add("\x00\xff")

	f.Fuzz(func(t *testing.T, text string) {
		ids := bpe.Encode(text)

		assert.Equal(t, text, bpe.Decode(ids))

		for _, id := range ids {
			assert.False(t, id.IsSpecial())
		}
	})
}
