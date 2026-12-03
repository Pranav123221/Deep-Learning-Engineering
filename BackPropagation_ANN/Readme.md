
# Backpropagation in Artificial Neural Networks (ANN) — Complete Mathematical Guide

## 1. Introduction to Backpropagation

Backpropagation (Backward Propagation of Errors) is an algorithm used to train Artificial Neural Networks (ANNs).

It calculates gradients of the loss function with respect to weights and biases using the Chain Rule of Calculus.

These gradients are used by optimization algorithms such as Gradient Descent to update network parameters and minimize prediction error.

### Main Steps

1. Forward Propagation
2. Loss Calculation
3. Output Layer Error Calculation
4. Hidden Layer Error Calculation
5. Gradient Calculation
6. Weight and Bias Updates
7. Repeating the process over multiple epochs

---

## 2. Architecture of an Artificial Neural Network

Consider a simple ANN consisting of:

- Input Layer: 2 neurons
- Hidden Layer: 2 neurons
- Output Layer: 1 neuron

```text
          INPUT LAYER

          x1       x2
           \       /
            \     /
             \   /

          HIDDEN LAYER

            h1   h2
             \   /
              \ /
               |
          OUTPUT LAYER

             y_hat
```

Each neuron performs two operations.

### Weighted Sum

$$
z = \sum_{i=1}^{n} w_i x_i + b
$$

### Activation Function

$$
a = f(z)
$$

Where:

| Symbol | Meaning |
|---|---|
| x | Input feature |
| w | Weight |
| b | Bias |
| z | Weighted sum |
| f | Activation function |
| a | Neuron activation |

---

## 3. Mathematical Foundations

### 3.1 Sigmoid Activation Function

The sigmoid activation function converts any real-valued input into a value between 0 and 1.

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

### 3.2 Derivative of Sigmoid

$$
\sigma'(z)=\sigma(z)(1-\sigma(z))
$$

Since:

$$
a=\sigma(z)
$$

Therefore:

$$
\boxed{\sigma'(z)=a(1-a)}
$$

### 3.3 Chain Rule

The Chain Rule calculates the derivative of composite functions.

If:

$$
y=f(g(x))
$$

Then:

$$
\frac{dy}{dx}
=
\frac{df}{dg}
\times
\frac{dg}{dx}
$$

This is the mathematical foundation of backpropagation.

---

## 4. Forward Propagation

Consider two input features:

$$
x_1=0.5,\qquad x_2=0.8
$$

### Initial Weights and Biases

**Input Layer → Hidden Layer**

| Parameter | Initial Value |
|---|---:|
| w1 | 0.1 |
| w2 | 0.2 |
| w3 | 0.3 |
| w4 | 0.4 |
| b_h1 | 0.1 |
| b_h2 | 0.1 |

**Hidden Layer → Output Layer**

| Parameter | Initial Value |
|---|---:|
| w5 | 0.5 |
| w6 | 0.6 |
| b_o | 0.1 |

### Step 1: Calculate Hidden Neuron 1

Weighted sum:

$$
z_{h1}=x_1w_1+x_2w_2+b_{h1}
$$

Substitute values:

$$
z_{h1}=(0.5)(0.1)+(0.8)(0.2)+0.1
$$

$$
z_{h1}=0.05+0.16+0.1
$$

$$
\boxed{z_{h1}=0.31}
$$

Apply sigmoid:

$$
a_{h1}=\frac{1}{1+e^{-0.31}}
$$

$$
\boxed{a_{h1}\approx0.576885}
$$

### Step 2: Calculate Hidden Neuron 2

$$
z_{h2}=x_1w_3+x_2w_4+b_{h2}
$$

$$
z_{h2}=(0.5)(0.3)+(0.8)(0.4)+0.1
$$

$$
z_{h2}=0.15+0.32+0.1
$$

$$
\boxed{z_{h2}=0.57}
$$

Apply sigmoid:

$$
a_{h2}=\frac{1}{1+e^{-0.57}}
$$

$$
\boxed{a_{h2}\approx0.638763}
$$

### Step 3: Calculate Output Neuron

The hidden-layer activations become inputs to the output neuron.

$$
z_o=a_{h1}w_5+a_{h2}w_6+b_o
$$

Substitute:

$$
z_o=(0.576885)(0.5)+(0.638763)(0.6)+0.1
$$

$$
z_o=0.288443+0.383258+0.1
$$

$$
\boxed{z_o\approx0.771701}
$$

Apply sigmoid:

$$
\hat y=\frac{1}{1+e^{-0.771701}}
$$

$$
\boxed{\hat y\approx0.683777}
$$

The predicted output is approximately 0.683777.

---

## 5. Loss Function Calculation

Suppose the actual target is:

$$
y=1
$$

For this example, we use Mean Squared Error with a factor of one-half.

$$
L=\frac{1}{2}(y-\hat y)^2
$$

Substitute:

$$
L=\frac{1}{2}(1-0.683777)^2
$$

$$
L=\frac{1}{2}(0.316223)^2
$$

$$
\boxed{L\approx0.050003}
$$

The objective of backpropagation is to minimize this loss.

---

## 6. Backpropagation: Output Layer

Backpropagation starts from the output neuron and propagates the error backward.

### Step 1: Derivative of Loss with Respect to Prediction

Our loss function is:

$$
L=\frac{1}{2}(y-\hat y)^2
$$

Differentiating:

$$
\frac{\partial L}{\partial \hat y}
=-(y-\hat y)
$$

Therefore:

$$
\boxed{
\frac{\partial L}{\partial \hat y}
=\hat y-y
}
$$

Substitute:

$$
\frac{\partial L}{\partial \hat y}
=0.683777-1
$$

$$
\boxed{
\frac{\partial L}{\partial \hat y}
\approx-0.316223
}
$$

### Step 2: Derivative of Output Activation

Since the output activation is sigmoid:

$$
\frac{\partial \hat y}{\partial z_o}
=\hat y(1-\hat y)
$$

Substitute:

$$
=0.683777(1-0.683777)
$$

$$
\boxed{
\frac{\partial \hat y}{\partial z_o}
\approx0.216232
}
$$

### Step 3: Calculate Output Error (Delta)

Using the Chain Rule:

$$
\delta_o=\frac{\partial L}{\partial z_o}
$$

$$
\delta_o=
\frac{\partial L}{\partial \hat y}
\times
\frac{\partial \hat y}{\partial z_o}
$$

Substitute:

$$
\delta_o=(-0.316223)(0.216232)
$$

$$
\boxed{\delta_o\approx-0.068378}
$$

### Step 4: Calculate Gradient of Output Weight w5

We know:

$$
z_o=a_{h1}w_5+a_{h2}w_6+b_o
$$

Differentiating with respect to w5:

$$
\frac{\partial z_o}{\partial w_5}=a_{h1}
$$

Applying Chain Rule:

$$
\frac{\partial L}{\partial w_5}
=
\frac{\partial L}{\partial z_o}
\times
\frac{\partial z_o}{\partial w_5}
$$

Therefore:

$$
\boxed{
\frac{\partial L}{\partial w_5}
=\delta_o a_{h1}
}
$$

Substitute:

$$
=(-0.068378)(0.576885)
$$

$$
\boxed{
\frac{\partial L}{\partial w_5}
\approx-0.039449
}
$$

### Step 5: Calculate Gradient of Output Weight w6

$$
\frac{\partial L}{\partial w_6}
=\delta_o a_{h2}
$$

$$
=(-0.068378)(0.638763)
$$

$$
\boxed{
\frac{\partial L}{\partial w_6}
\approx-0.043679
}
$$

### Step 6: Calculate Output Bias Gradient

Since:

$$
\frac{\partial z_o}{\partial b_o}=1
$$

Therefore:

$$
\frac{\partial L}{\partial b_o}
=\delta_o\times1
$$

$$
\boxed{
\frac{\partial L}{\partial b_o}
\approx-0.068378
}
$$

---

## 7. Backpropagation: Hidden Layer

Now the error is propagated from the output layer to the hidden layer.

### Step 1: Calculate Hidden Neuron 1 Delta

Using the Chain Rule:

$$
\delta_{h1}=\frac{\partial L}{\partial z_{h1}}
$$

$$
\delta_{h1}
=
\frac{\partial L}{\partial z_o}
\times
\frac{\partial z_o}{\partial a_{h1}}
\times
\frac{\partial a_{h1}}{\partial z_{h1}}
$$

We know:

$$
\frac{\partial L}{\partial z_o}=\delta_o
$$

$$
\frac{\partial z_o}{\partial a_{h1}}=w_5
$$

$$
\frac{\partial a_{h1}}{\partial z_{h1}}
=a_{h1}(1-a_{h1})
$$

Combining:

$$
\boxed{
\delta_{h1}
=
\delta_o w_5 a_{h1}(1-a_{h1})
}
$$

Substitute:

$$
=(-0.068378)(0.5)(0.576885)(1-0.576885)
$$

$$
\boxed{\delta_{h1}\approx-0.008343}
$$

### Step 2: Calculate Hidden Neuron 2 Delta

Similarly:

$$
\delta_{h2}
=
\delta_o w_6 a_{h2}(1-a_{h2})
$$

Substitute:

$$
=(-0.068378)(0.6)(0.638763)(1-0.638763)
$$

$$
\boxed{\delta_{h2}\approx-0.009461}
$$

---

## 8. Calculate Hidden Layer Weight Gradients

Now calculate gradients for weights connecting the input layer to the hidden layer.

### Gradient of w1

Since:

$$
z_{h1}=x_1w_1+x_2w_2+b_{h1}
$$

$$
\frac{\partial z_{h1}}{\partial w_1}=x_1
$$

Therefore:

$$
\boxed{
\frac{\partial L}{\partial w_1}
=\delta_{h1}x_1
}
$$

Substitute:

$$
=(-0.008343)(0.5)
$$

$$
\boxed{
\frac{\partial L}{\partial w_1}
\approx-0.004172
}
$$

### Gradient of w2

$$
\frac{\partial L}{\partial w_2}
=\delta_{h1}x_2
$$

$$
=(-0.008343)(0.8)
$$

$$
\boxed{
\frac{\partial L}{\partial w_2}
\approx-0.006674
}
$$

### Gradient of w3

$$
\frac{\partial L}{\partial w_3}
=\delta_{h2}x_1
$$

$$
=(-0.009461)(0.5)
$$

$$
\boxed{
\frac{\partial L}{\partial w_3}
\approx-0.004730
}
$$

### Gradient of w4

$$
\frac{\partial L}{\partial w_4}
=\delta_{h2}x_2
$$

$$
=(-0.009461)(0.8)
$$

$$
\boxed{
\frac{\partial L}{\partial w_4}
\approx-0.007569
}
$$

### Hidden Layer Bias Gradients

For the first hidden neuron:

$$
\frac{\partial L}{\partial b_{h1}}
=\delta_{h1}
$$

$$
\boxed{
\frac{\partial L}{\partial b_{h1}}
\approx-0.008343
}
$$

For the second hidden neuron:

$$
\frac{\partial L}{\partial b_{h2}}
=\delta_{h2}
$$

$$
\boxed{
\frac{\partial L}{\partial b_{h2}}
\approx-0.009461
}
$$

---

## 9. Gradient Descent: Weight and Bias Updates

After calculating all gradients, we update weights and biases using Gradient Descent.

### Weight Update Formula

$$
\boxed{
w_{new}=w_{old}-\eta\frac{\partial L}{\partial w}
}
$$

### Bias Update Formula

$$
\boxed{
b_{new}=b_{old}-\eta\frac{\partial L}{\partial b}
}
$$

Where:

- w_old: Previous weight
- w_new: Updated weight
- η: Learning rate
- ∂L/∂w: Weight gradient

Assume:

$$
\eta=0.1
$$

### Update Output Weights

For w5:

$$
w_5^{new}=0.5-(0.1)(-0.039449)
$$

$$
\boxed{w_5^{new}\approx0.503945}
$$

For w6:

$$
w_6^{new}=0.6-(0.1)(-0.043679)
$$

$$
\boxed{w_6^{new}\approx0.604368}
$$

### Update Output Bias

$$
b_o^{new}=0.1-(0.1)(-0.068378)
$$

$$
\boxed{b_o^{new}\approx0.106838}
$$

### Update Hidden Weights

| Parameter | Update Calculation | New Value |
|---|---|---:|
| w1 | 0.1 - 0.1(-0.004172) | 0.100417 |
| w2 | 0.2 - 0.1(-0.006674) | 0.200667 |
| w3 | 0.3 - 0.1(-0.004730) | 0.300473 |
| w4 | 0.4 - 0.1(-0.007569) | 0.400757 |

### Update Hidden Biases

| Parameter | Update Calculation | New Value |
|---|---|---:|
| b_h1 | 0.1 - 0.1(-0.008343) | 0.100834 |
| b_h2 | 0.1 - 0.1(-0.009461) | 0.100946 |

---

## 10. Complete Gradient Summary

| Parameter | Gradient |
|---|---:|
| w1 | -0.004172 |
| w2 | -0.006674 |
| w3 | -0.004730 |
| w4 | -0.007569 |
| w5 | -0.039449 |
| w6 | -0.043679 |
| b_h1 | -0.008343 |
| b_h2 | -0.009461 |
| b_o | -0.068378 |

*Values are rounded; minor differences may occur due to numerical precision.*

---

## 11. What Happens After One Iteration?

After updating all weights and biases:

1. Updated parameters are used in another forward propagation.
2. A new prediction is generated.
3. The new loss is calculated.
4. Backpropagation calculates new gradients.
5. Gradient Descent updates the parameters again.

This process continues for multiple epochs.

### Complete Training Cycle

$$
\text{Forward Propagation}
$$

$$
\downarrow
$$

$$
\text{Loss Calculation}
$$

$$
\downarrow
$$

$$
\text{Backward Propagation}
$$

$$
\downarrow
$$

$$
\text{Gradient Calculation}
$$

$$
\downarrow
$$

$$
\text{Weight and Bias Update}
$$

$$
\downarrow
$$

$$
\text{Repeat for Multiple Epochs}
$$

---

## 12. General Mathematical Formulas of Backpropagation

For a neural network with sigmoid activation and MSE loss:

### Output Layer Delta

$$
\boxed{
\delta^{(L)}
=
(a^{(L)}-y)\odot f'(z^{(L)})
}
$$

### Hidden Layer Delta

$$
\boxed{
\delta^{(l)}
=
(W^{(l+1)})^T
\delta^{(l+1)}
\odot f'(z^{(l)})
}
$$

### Weight Gradient

$$
\boxed{
\frac{\partial L}{\partial W^{(l)}}
=
\delta^{(l)}(a^{(l-1)})^T
}
$$

### Bias Gradient

$$
\boxed{
\frac{\partial L}{\partial b^{(l)}}
=
\delta^{(l)}
}
$$

### Weight Update

$$
\boxed{
W^{(l)}_{new}
=
W^{(l)}_{old}
-
\eta
\frac{\partial L}{\partial W^{(l)}}
}
$$

### Bias Update

$$
\boxed{
b^{(l)}_{new}
=
b^{(l)}_{old}
-
\eta
\frac{\partial L}{\partial b^{(l)}}
}
$$

Where:

- L: Final layer index
- l: Current layer index
- ⊙: Element-wise multiplication
- Wᵀ: Transpose of weight matrix
- η: Learning rate

---

## 13. Python Implementation

The following implementation builds a small ANN and trains it using manually implemented forward propagation and backpropagation.

```python
import numpy as np

# Sigmoid activation
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# Derivative of sigmoid
def sigmoid_derivative(a):
    return a * (1 - a)


# Input data
X = np.array([[0.5, 0.8]])

# Target output
y = np.array([[1.0]])

# Initialize weights and biases
W1 = np.array([
    [0.1, 0.3],
    [0.2, 0.4]
])

b1 = np.array([[0.1, 0.1]])

W2 = np.array([
    [0.5],
    [0.6]
])

b2 = np.array([[0.1]])

learning_rate = 0.1
epochs = 10000


for epoch in range(epochs):

    # FORWARD PROPAGATION

    z1 = X @ W1 + b1
    a1 = sigmoid(z1)

    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    # Loss calculation
    loss = 0.5 * np.mean((y - a2) ** 2)

    # BACKPROPAGATION

    # Output layer delta
    delta2 = (
        (a2 - y) *
        sigmoid_derivative(a2)
    )

    # Output layer gradients
    dW2 = a1.T @ delta2
    db2 = delta2

    # Hidden layer delta
    delta1 = (
        (delta2 @ W2.T) *
        sigmoid_derivative(a1)
    )

    # Hidden layer gradients
    dW1 = X.T @ delta1
    db1 = delta1

    # PARAMETER UPDATES

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if epoch % 1000 == 0:
        print(
            f"Epoch: {epoch}, "
            f"Loss: {loss:.6f}, "
            f"Prediction: {a2[0, 0]:.6f}"
        )

print("\nFinal Prediction:", a2)
print("Final Loss:", loss)
```

---

## 14. Important Concepts Related to Backpropagation

| Concept | Purpose |
|---|---|
| Forward Propagation | Generates predictions |
| Loss Function | Measures prediction error |
| Chain Rule | Calculates derivatives |
| Gradient | Measures loss sensitivity |
| Backpropagation | Calculates gradients backward |
| Gradient Descent | Updates parameters |
| Learning Rate | Controls update magnitude |
| Epoch | One complete training pass over the dataset |
| Batch | Samples processed together |
| Convergence | Stabilization of optimization |

---

## 15. Limitations of Backpropagation

### 1. Vanishing Gradients

Gradients can become extremely small in deep networks, slowing learning in earlier layers.

### 2. Exploding Gradients

Gradients can become excessively large, causing unstable parameter updates.

### 3. Local Minima and Saddle Points

Optimization can encounter difficult regions of the loss surface.

### 4. Learning Rate Sensitivity

An unsuitable learning rate can slow training or prevent convergence.

### 5. Computational Cost

Deep neural networks require significant computational resources.

---

## 16. Conclusion

Backpropagation is the fundamental mechanism that allows Artificial Neural Networks to learn from data.

It calculates gradients using the Chain Rule, propagates errors from the output layer toward hidden layers, and provides the gradients required to update weights and biases.

The complete process can be summarized as:

$$
\boxed{
\text{Forward Pass}
\rightarrow
\text{Loss}
\rightarrow
\text{Backward Pass}
\rightarrow
\text{Gradient Descent}
}
$$

Understanding the mathematical derivation of backpropagation is essential for learning Deep Learning architectures such as:

- Artificial Neural Networks (ANN)
- Convolutional Neural Networks (CNN)
- Recurrent Neural Networks (RNN)
- Long Short-Term Memory Networks (LSTM)
- Transformers

**Backpropagation is the mathematical foundation behind the training of modern deep neural networks.**
