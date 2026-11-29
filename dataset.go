package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
)

type Message struct {
	Role    TokenID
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

	roles := map[string]TokenID{
		"user":      TokenUser,
		"assistant": TokenAssistant,
		"system":    TokenSystem,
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

func (d *Dataset) Learn(t *Tokenizer) {
	for _, conversation := range d.Conversations {
		for _, message := range conversation.Messages {
			t.Learn(message.Content)
		}
	}
}

func (c Conversation) Encode(t *Tokenizer) []TokenID {
	ids := []TokenID{TokenBOS}

	for _, message := range c.Messages {
		ids = append(ids, message.Role)
		ids = append(ids, t.Encode(message.Content)...)
	}

	return append(ids, TokenEOS)
}
