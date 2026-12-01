package main

import (
	"fmt"
	"math"
	"os"

	"gopkg.in/yaml.v3"
)

type Config struct {
	VocabSize     int      `yaml:"vocab_size"`
	ContextSize   int      `yaml:"context_size"`
	HiddenSize    int      `yaml:"hidden_size"`
	EmbeddingSize int      `yaml:"embedding_size"`
	Epochs        int      `yaml:"epochs"`
	LearningRate  float64  `yaml:"learning_rate"`
	From          string   `yaml:"from"`
	Data          []string `yaml:"data"`
}

func loadConfig() (*Config, error) {
	file, err := os.Open("config.yaml")
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var config Config

	decoder := yaml.NewDecoder(file)
	decoder.KnownFields(true)

	if err := decoder.Decode(&config); err != nil {
		return nil, err
	}

	if config.Epochs <= 0 ||
		config.LearningRate <= 0 ||
		math.IsNaN(config.LearningRate) ||
		math.IsInf(config.LearningRate, 0) ||
		len(config.Data) == 0 {
		return nil, fmt.Errorf("invalid training configuration")
	}

	return &config, nil
}
