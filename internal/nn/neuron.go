package nn

import "math/rand"

type Neuron struct {
	Weights []float64
	Bias    float64
}

func NewNeuron(inputSize int) *Neuron {
	weights := make([]float64, inputSize)

	for i := range inputSize {
		weights[i] = rand.Float64()*0.2 - 0.1
	}

	return &Neuron{Weights: weights}
}

func (n *Neuron) Forward(inputs []float64) float64 {
	size := len(n.Weights)
	if len(inputs) != size {
		panic("Input size mismatch")
	}

	var result float64
	for i := range size {
		result += inputs[i] * n.Weights[i]
	}

	return result + n.Bias
}

func (n *Neuron) Loss(inputs []float64, expected float64) float64 {
	err := n.Forward(inputs) - expected
	return err * err
}

func (n *Neuron) Gradients(inputs []float64, expected float64) (dw []float64, db float64) {
	prediction := n.Forward(inputs)
	err := prediction - expected

	db = 2 * err

	dw = make([]float64, len(inputs))
	for i, input := range inputs {
		dw[i] = 2 * err * input
	}
	return
}

func (n *Neuron) Train(inputs []float64, expected, learningRate float64) {
	dw, db := n.Gradients(inputs, expected)

	for i := range dw {
		n.Weights[i] -= learningRate * dw[i]
	}
	n.Bias -= learningRate * db
}

func (n *Neuron) Backward(
	inputs []float64,
	gradient float64,
) (dw []float64, db float64, dx []float64) {
	size := len(inputs)
	if size != len(n.Weights) {
		panic("Input size mismatch")
	}

	dw = make([]float64, size)
	dx = make([]float64, size)

	db = gradient

	for i, input := range inputs {
		dw[i] = gradient * input
		dx[i] = gradient * n.Weights[i]
	}

	return
}
