
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModel

torch.manual_seed(42)

# =====================================================
# PART 1: MANUAL MULTI-HEAD ATTENTION
# =====================================================

print("\n===== PART 1: MANUAL MULTI-HEAD ATTENTION =====")

# Model dimension = 4
# Number of heads = 2
# Dimension of each head = 2

batch_size = 1
seq_length = 3
d_model = 4
num_heads = 2
head_dim = d_model // num_heads

# Sample input: 3 tokens, each with 4 dimensions
X = torch.randn(batch_size, seq_length, d_model)

# Weight matrices
Wq = torch.randn(d_model, d_model)
Wk = torch.randn(d_model, d_model)
Wv = torch.randn(d_model, d_model)

# Output projection matrix
Wo = torch.randn(d_model, d_model)

# Calculate Query, Key and Value
Q = X @ Wq
K = X @ Wk
V = X @ Wv

# Split into 2 heads
def split_heads(tensor):
    return tensor.view(
        batch_size, seq_length, num_heads, head_dim
    ).transpose(1, 2)

Q_heads = split_heads(Q)
K_heads = split_heads(K)
V_heads = split_heads(V)

print("Query shape:", Q_heads.shape)
print("Key shape:", K_heads.shape)
print("Value shape:", V_heads.shape)

# Calculate attention for each head
scores = torch.matmul(
    Q_heads, K_heads.transpose(-2, -1)
) / (head_dim ** 0.5)

attention_weights = F.softmax(scores, dim=-1)

head_outputs = torch.matmul(attention_weights, V_heads)

print("\nAttention weights shape:", attention_weights.shape)
print("Head outputs shape:", head_outputs.shape)

# Concatenate both heads
concatenated = head_outputs.transpose(1, 2).contiguous().view(
    batch_size, seq_length, d_model
)

print("\nConcatenated shape:", concatenated.shape)

# Apply output projection
final_output = concatenated @ Wo

print("Final output shape:", final_output.shape)
print("\nFinal output:")
print(final_output)


# =====================================================
# PART 2: HUGGING FACE ATTENTION INSPECTION
# =====================================================

print("\n===== PART 2: HUGGING FACE ATTENTION =====")

model_name = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModel.from_pretrained(
    model_name,
    attn_implementation="eager"
)

model.eval()

sentence = "The bank by the river was steep"

inputs = tokenizer(sentence, return_tensors="pt")

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)

print("\nInput sentence:", sentence)
print("Tokens:", tokens)

# Request attention weights
with torch.no_grad():
    outputs = model(
        **inputs,
        output_attentions=True
    )

# Get attention from the first transformer layer
# Shape: (batch, heads, sequence, sequence)
attention = outputs.attentions[0]

print("\nAttention tensor shape:", attention.shape)

# Find the position of the word 'bank'
bank_index = tokens.index("bank")

# Select head 0
head_number = 0

bank_attention = attention[0, head_number, bank_index, :]

print("\nAttention of word 'bank' from Head 0:")

for token, score in zip(tokens, bank_attention.tolist()):
    print(f"{token:12s}: {score:.4f}")


# =====================================================
# PART 3: BONUS - ATTENTION HEATMAP
# =====================================================

print("\n===== PART 3: ATTENTION HEATMAP =====")

# First layer, first attention head
attention_matrix = attention[0, head_number].numpy()

plt.figure(figsize=(10, 8))

plt.imshow(
    attention_matrix,
    cmap="viridis",
    interpolation="nearest"
)

plt.xticks(range(len(tokens)), tokens, rotation=45)
plt.yticks(range(len(tokens)), tokens)

plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")

plt.title("BERT Multi-Head Attention - Head 0")

plt.colorbar(label="Attention Score")

plt.tight_layout()

plt.savefig("attention_heatmap.png", dpi=300)

plt.show()

print("\nHeatmap saved as attention_heatmap.png")

print("\n===== TASK 2 COMPLETED SUCCESSFULLY =====")
