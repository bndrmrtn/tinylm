package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
)

func runInspect(args []string) error {
	flags := flag.NewFlagSet("inspect", flag.ContinueOnError)
	ref := flags.String("model", defaultModel, "Model to inspect")

	if err := flags.Parse(args); err != nil {
		return err
	}

	if flags.NArg() != 0 {
		return fmt.Errorf("unexpected inspect arguments")
	}

	cache, err := loadModel(*ref)
	if err != nil {
		return err
	}

	path, err := modelPath(*ref)
	if err != nil {
		return err
	}

	output := filepath.Join(filepath.Dir(path), "model.json")

	file, err := os.Create(output)
	if err != nil {
		return err
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")

	if err := encoder.Encode(cache); err != nil {
		return err
	}

	if err := file.Close(); err != nil {
		return err
	}

	fmt.Println("Model:", *ref)
	fmt.Println("Parameters:", cache.Model.ParameterCount())
	fmt.Println("Vocabulary:", cache.Tokenizer.Size())
	fmt.Println("Context size:", cache.Model.ContextSize)
	fmt.Println("Exported to:", output)

	return nil
}
