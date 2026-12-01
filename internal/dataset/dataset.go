package dataset

import (
	"bufio"
	"fmt"
	"os"
	"strings"

	"github.com/bndrmrtn/tinylm/internal/tokenizer"
)

type Message struct {
	Role    tokenizer.TokenID
	Content string
}

type Conversation struct {
	Messages []Message
}

type Dataset struct {
	Conversations []Conversation
}

func LoadDataset(path string) (*Dataset, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	dataset := &Dataset{}
	conversation := Conversation{}

	flush := func() {
		if len(conversation.Messages) == 0 {
			return
		}

		dataset.Conversations = append(
			dataset.Conversations,
			conversation,
		)

		conversation = Conversation{}
	}

	roles := map[string]tokenizer.TokenID{
		"user":      tokenizer.TokenUser,
		"assistant": tokenizer.TokenAssistant,
		"system":    tokenizer.TokenSystem,
	}

	scanner := bufio.NewScanner(file)
	lineNumber := 0

	for scanner.Scan() {
		lineNumber++
		line := strings.TrimSpace(scanner.Text())

		if line == "" {
			flush()
			continue
		}

		prefix, content, ok := strings.Cut(line, ":")
		if !ok {
			return nil, fmt.Errorf("line %d: missing role separator", lineNumber)
		}

		role, exists := roles[strings.TrimSpace(prefix)]
		if !exists {
			return nil, fmt.Errorf("line %d: unknown role %q", lineNumber, prefix)
		}

		content = strings.TrimSpace(content)
		if content == "" {
			return nil, fmt.Errorf("line %d: empty message", lineNumber)
		}

		conversation.Messages = append(conversation.Messages, Message{
			Role:    role,
			Content: content,
		})
	}

	if err := scanner.Err(); err != nil {
		return nil, err
	}

	flush()

	return dataset, nil
}

func (d *Dataset) Learn(t *tokenizer.BPETokenizer, vocabSize int) {
	var texts []string

	for _, conversation := range d.Conversations {
		for _, message := range conversation.Messages {
			texts = append(texts, message.Content)
		}
	}

	t.Learn(texts, vocabSize)
}

func (c Conversation) Encode(t *tokenizer.BPETokenizer) []tokenizer.TokenID {
	ids := []tokenizer.TokenID{tokenizer.TokenBOS}

	for _, message := range c.Messages {
		ids = append(ids, message.Role)
		ids = append(ids, t.Encode(message.Content)...)
		ids = append(ids, tokenizer.TokenEOT)
	}

	return append(ids, tokenizer.TokenEOS)
}
