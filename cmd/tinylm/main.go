package main

import (
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
)

const defaultModel = "tiny:v1"

func main() {
	log.SetFlags(0)

	if err := run(os.Args[1:]); err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			log.Fatal(err)
		}
	}
}

func run(args []string) error {
	if len(args) == 0 {
		printUsage()
		return nil
	}

	switch args[0] {
	case "train":
		return runTrain(args[1:])
	case "prompt":
		return runPrompt(args[1:])
	case "inspect":
		return runInspect(args[1:])
	case "models":
		return runModels()
	case "help", "-h", "--help":
		printUsage()
		return nil
	default:
		return fmt.Errorf("unknown command: %s", args[0])
	}
}

func printUsage() {
	fmt.Print(`TinyLM - Language model from scratch

Usage:
  tinylm train <name:version>
  tinylm prompt [--model=name:version] [--temperature=0.4]
  tinylm inspect [--model=name:version]
  tinylm models
  tinylm help
`)
}
