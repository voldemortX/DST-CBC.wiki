Welcome to the DST-CBC wiki!

First of all, you should've read the paper.

If you've read the paper, you'll find **DST-CBC** has two parts, i.e. DST & CBC.

## Main algorithm breakdown

DST is a loss correction scheme in training, thus it is implemented as a customized loss class in *losses.py*.

Specifically, in these few lines of code:

```
...
# Preparations
probabilities = inputs.softmax(dim=1).clone().detach()
indices = targets.unsqueeze(1).clone().detach()
indices[indices == self.ignore_index] = 0  # Just set them to anything, since they will be ignored later

# Current model confidence extraction
probabilities = probabilities.gather(dim=1, index=indices).squeeze(1)

# Loss correction
probabilities[split_index:] = 1
probabilities[:split_index] = probabilities[:split_index] ** self.gamma
total_loss = (total_loss * probabilities).sum() / (targets != self.ignore_index).sum()
...
```

CBC is a bit more complex, since it is a pseudo labeling scheme adapted mainly from the CBST paper.
The main goal in implementing a pseudo labeling scheme is to save time and memory usage (please look to the comments in the code for detailed efficiency considerations).
Our implementation of the main algorithm is the two functions in *all_utils.py* where we keep most of the computations in **tensors** and in **GPU**.

The curriculum can be seen as iterations of a class-balanced pseudo labeling process. And a class-balanced labeling process is implemented as 3 steps in our code:

1. One forward pass of all unlabeled data and accumulate all prediction confidences in a numpy array each for every class (Since GPU memory is limited). Beware *all* unlabeled data is actually sampled by 1/16 in practice, as we find this sampling ratio yields both good accuracy and speed.

2. When we have got loads of pixels' predictions, we sort them and find the confidence threshold. For instance, if we are selecting top 20% pseudo labels in this process then we find the confidence ranked at exactly 20% for every class and record them.

3. When we have got the class-wise thresholds. We do another forward pass on all the unlabeled data and select confident enough pixels by setting not so confident ones to class 255 and store the pseudo labels to disk.

Note that possible change on the data structure like the use of heaps, or try to use a buffer to avoid concatenation operations in step 1, or store predictions in step 1 might further make the CBC part more efficient. But the whole process only takes a few minutes in practice, so we didn't bother to further improve it.

If you can boost the efficiency, you're welcomed to open a PR.

## Deeper understanding

To read the whole code, you should start with *main.py* and then the .py files it imports. Other main*.py files are for various ablation studies.