# Task 2 – Multi-Head Attention

## Objective
Implement Multi-Head Attention using PyTorch and inspect pretrained BERT attention weights using Hugging Face.

## Requirements Completed

1. Implemented Multi-Head Attention with 2 heads, each having dimension 2.
2. Calculated Query, Key and Value matrices.
3. Split computations into two attention heads.
4. Concatenated both heads and applied output projection.
5. Used Hugging Face BERT to inspect attention weights for the word "bank" in the sentence "The bank by the river was steep".
6. Printed attention scores for one attention head.
7. Explained the advantages of multiple attention heads.
8. Explained causal masking in decoder attention.

## Bonus Challenge
Generated an attention heatmap with token labels and saved it as `attention_heatmap.png`.

## Technologies Used
- Python 3.13
- PyTorch
- Hugging Face Transformers
- Matplotlib

## Files
- `task2_multi_head_attention.py` – Main implementation.
- `attention_heatmap.png` – Attention visualization.
- `README.md` – Project documentation.

## Conclusion
Successfully implemented Multi-Head Attention and inspected real attention weights from a pretrained BERT model.