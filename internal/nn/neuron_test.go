package nn

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestNewNeuron(t *testing.T) {
	var size = 5
	n := NewNeuron(size)

	assert.Len(t, n.Weights, size, "Correct neuron weight count")

	assert.Zero(t, n.Bias, "Initial bias")

	for _, weight := range n.Weights {
		assert.GreaterOrEqual(t, weight, -0.1, "Weight should be greater or equal to -0.1")
		assert.Less(t, weight, 0.1, "Weight should be less than 0.1")
	}
}

func TestNeuronForward(t *testing.T) {
	n := &Neuron{
		Weights: []float64{2, -3}, // formula w (hand-set for test)
		Bias:    0.5,
	}

	inputs := []float64{4, 2} // formula x

	// neuron formula: y = x1w1 + x2w2 + b (bias)

	// evaluated result
	expected := 2.5

	// neuron result
	actual := n.Forward(inputs)

	assert.InDelta(t, expected, actual, 1e-6) // maximum diff: 0.000001
}

func TestNeuronForwardInvalidSize(t *testing.T) {
	n := NewNeuron(2)

	assert.PanicsWithValue(t, "Input size mismatch", func() {
		n.Forward([]float64{2})
	}, "Test too little forward input")

	assert.PanicsWithValue(t, "Input size mismatch", func() {
		n.Forward([]float64{1, 2, 3})
	}, "Test too much forward input")
}

func TestNeuronLoss(t *testing.T) {
	n := &Neuron{
		Weights: []float64{2, -3},
		Bias:    0.5,
	}

	inputs := []float64{4, 2}
	expected := 1.0

	assert.Equal(t, 2.25, n.Loss(inputs, expected), "Loss calculation should be correct")

	expected = 2.5
	assert.Zero(t, n.Loss(inputs, expected), "Loss calculation should be correct")
}

func TestNeuronGradients(t *testing.T) {
	n := &Neuron{
		Weights: []float64{2, -3},
		Bias:    0.5,
	}

	inputs := []float64{4, 2}
	expected := 1.0

	dw, db := n.Gradients(inputs, expected)

	expectedDb := 3.0
	expectedDw := []float64{
		12, // 2 * err * inputs[0]
		6,  // 2 * err * inputs[1]
	}

	assert.InDelta(t, expectedDb, db, 1e-6)
	assert.InDeltaSlice(t, expectedDw, dw, 1e-6)
}

func TestNeuronTrain(t *testing.T) {
	n := &Neuron{
		Weights: []float64{2, -3},
		Bias:    0.5,
	}

	inputs := []float64{4, 2}
	expected := 1.0
	learningRate := 0.01

	n.Train(inputs, expected, learningRate)

	// TODO: Verify updated weights and bias.
}
