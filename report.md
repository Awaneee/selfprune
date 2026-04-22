# Self-Pruning Neural Network

## Why L1 on Gates Encourages Sparsity

Each weight in the network is multiplied by a gate value between 0 and 1. These gates are learned during training.

An L1 penalty is applied to the gates:

SparsityLoss = sum(gates)

L1 regularization encourages many values to move toward zero. Since gates directly scale the weights, pushing gates to zero effectively removes those weights from the network.

---

## Results

| Lambda | Test Accuracy | Sparsity (%) |
|--------|--------------|--------------|
| 1e-5   | 0.5619       | 40.41        |
| 1e-4   | 0.5340       | 94.97        |
| 1e-3   | 0.4326       | 99.85        |

---

## Observations

With a small lambda (1e-5), the model maintains higher accuracy (~56%) with moderate sparsity (~40%).

As lambda increases, sparsity increases significantly. At lambda = 1e-4, the model achieves ~95% sparsity with a noticeable drop in accuracy.

At lambda = 1e-3, the network becomes almost fully pruned (~99.85%), leading to a large reduction in accuracy.

This demonstrates a clear trade-off between model compression and performance.

---

## Additional Insight

The gap between soft accuracy and hard-pruned accuracy increases with higher lambda values. This suggests that many gate values become very small but not exactly zero during training, and thresholding them leads to further accuracy loss.

---

## Gate Distribution

The distribution of gate values shows:
- A spike near zero, indicating pruned weights
- Remaining values away from zero, indicating important connections

This confirms that the model successfully learns to remove unnecessary weights during training.

# In the output image 
The plot shown corresponds to the highest λ value (1e-3), where the network achieves maximum sparsity, making the pruning behavior most clearly visible.