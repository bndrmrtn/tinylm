# TinyLM

TinyLM is a super **tiny** experimental language model written entirely in Go, without CGO or external machine learning frameworks.

The main goal of this project is to explore and understand how language models actually work under the hood.

> TinyLM currently runs entirely on the CPU, including both training and inference. There is no GPU acceleration yet, so training larger models can take quite a while.

## Installation

With Go installed, simply run:

```bash
go install github.com/bndrmrtn/tinylm/cmd/tinylm@latest
```

The project currently uses Go `1.27.3`.

## Usage

TinyLM provides a pretty straightforward command-line interface.

| Command | Description |
| --- | --- |
| `tinylm help` | Displays a simple help message. |
| `tinylm models` | Lists available models with their status and size. |
| `tinylm inspect [--model=name:version]` | Generates a JSON file to explore the internals of a specified model. |
| `tinylm prompt [--model=name:version] [--temperature=0.4]` | Starts a chat session with the selected model and temperature. Set the temperature to `0` to always select the most likely next token. |
| `tinylm train <name:version> [--resume]` | Starts or resumes model training. See the training guide below. |

## Training

Training **TinyLM** is quite simple. First, create a `config.yaml` file to configure your training session.

>  Since training is currently CPU-only, I recommend starting with smaller models and gradually increasing their size. Feel free to experiment, but keep in mind that larger models can take several hours to train.

```yaml
vocab_size: 512
context_size: 32
hidden_size: 64
embedding_size: 16

epochs: 100
learning_rate: 0.001

# Optional parent model for continued training.
from: ""

data:
  - data/conversations.txt
```

This is just a sample configuration. Feel free to experiment with the parameters and see how they affect your model.

Currently, the `config.yaml` file should be located in the directory where you run the **TinyLM CLI**.

To start training, simply run:

```bash
tinylm train tiny:v1
```

During training, TinyLM displays information about the model, the current training loss, progress, and estimated time remaining.

### Model storage

Everything related to your model is stored inside the `bin/models/<name>/<version>/` directory.

```text
bin/models/tiny/v1/
├── .train.lock
├── config.yaml
├── metrics.csv
├── progress.log
└── model.gob
```

- `.train.lock` prevents multiple processes from training the same model at once.
- `config.yaml` is a copy of the configuration used for training.
- `metrics.csv` contains the loss, perplexity, and duration of each completed epoch.
- `progress.log` contains detailed training logs.
- `model.gob` contains the trained model and its tokenizer.

### Interrupting and resuming training

Training can take quite a while, especially with larger models.

You can safely interrupt training with `Ctrl+C`. TinyLM saves the current state into a `model.part.gob` file, allowing you to continue training later.

```bash
tinylm train tiny:v1 --resume
```

You can even chat with a partially trained model without finishing the entire training process.

```bash
tinylm prompt --model=tiny:v1
```

TinyLM automatically saves a checkpoint after every completed epoch, so you don't have to worry about losing all your progress.
