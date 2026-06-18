import torch
import torch.nn as nn
from torch.nn import functional as F
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# hyperparameters
batch_size=64
block_size=256
eval_iter = 200
eval_interval=500
max_iter=5000
learning_rate = 3e-4
n_embd=384 # n_emd/n_head = 64 a standard
n_head=6
n_layer=6
dropout=0.2
with open('input.txt', 'r', encoding='utf-8') as f:
  text = f.read()
print("lenght of the dataset in characters: ", len(text))
#first 1000 of the characters
print(text[:1000])
chars=sorted(list(set(text)))
vocab_size=len(chars)
print(''.join(chars))
print(vocab_size)
# create a mapping for the characters to tokenie then
stoi={ch:i for i,ch in enumerate(chars)}
itos={i:ch for i,ch in enumerate(chars)}
encode= lambda s: [stoi[c] for c in s] #encoder: take a string. output a list of integers
decode= lambda l: ''.join([itos[i] for i in l]) #decoder: take a list of integers. output a string
print(encode("hii there"))
print(decode(encode("hii there")))
# tokenizing the whole dataset
data=torch.tensor(encode(text), dtype=torch.long)
print(data.shape, data.dtype)
print(data[:1000])
# spliting the dataset into training and validation dataset
n = int(0.9*len(data))
train_data= data[:n]
val_data=data[n:]
train_data[:block_size+1]
x=train_data[:block_size]
y=train_data[1:block_size+1]
for t in range(block_size):
  context = x[:t+1]
  target=y[t]
  print(f"when input is {context} the target: {target}")
x=train_data[:block_size]
y=train_data[1:block_size+1]
for t in range(block_size):
  context = x[:t+1]
  target=y[t]
  print(f"when input is {context} the target: {target}")
# creating batches
torch.manual_seed(1337)
def get_batch(split):
  # generate a small batch of data of inputs X and Y
  data = train_data if split == 'train' else val_data
  ix=torch.randint(len(data)-block_size, (batch_size,))
  x = torch.stack([data[i:i+block_size] for i in ix])
  y = torch.stack([data[i+1:i+block_size+1] for i in ix])
  x, y = x.to(device), y.to(device)
  return x, y

torch.manual_seed(1337)

@torch.no_grad()
def estimate_loss():
  out = {}
  model.eval()
  for split in ['train', 'val']:
    losses = torch.zeros(eval_iter)
    for k in range(eval_iter):
      X, Y = get_batch(split)
      logits, loss = model(X, Y)
      losses[k] = loss.item()
    out[split] = losses.mean()
  model.train()
  return out

#this does the communication
class MultiHeadAttention(nn.Module):
  def __init__(self, num_heads, head_size):
    super().__init__()
    self.heads=nn.ModuleList([Head(head_size) for _ in range(num_heads)])
    self.proj=nn.Linear(n_embd, n_embd)
    self.dropout = nn.Dropout(dropout)

  def forward(self, x):
    out=torch.cat([h(x) for h in self.heads], dim=-1) # B, T, C
    out=self.dropout(self.proj(out))
    return out

# this does the computation
class FeedForward(nn.Module):
  #a simple linear layer followed by non linearality
  def __init__(self, n_embd):
    super().__init__()
    self.net=nn.Sequential(
      nn.Linear(n_embd, 4*n_embd),
      nn.ReLU(),
      nn.Linear(4*n_embd, n_embd),
      nn.Dropout(dropout),
    )

  def forward(self, x):
    return self.net(x)

class Head(nn.Module):
  # one head of self-attention
  def __init__(self, head_size):
    super().__init__()
    self.key=nn.Linear(n_embd, head_size, bias=False)
    self.query=nn.Linear(n_embd, head_size, bias=False)
    self.value=nn.Linear(n_embd, head_size, bias=False)
    self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
    self.dropout = nn.Dropout(dropout)

  def forward(self, x):
    B, T, C = x.shape
    k=self.key(x) # B, T, C
    q=self.query(x) # B, T, C
    # compute attention scores
    wei= q @ k.transpose(-2, -1) * (k.shape[-1]**-0.5) #(B, T, 16) @ (B, 16, T) ----> (B, T, T)
    wei = wei.masked_fill(self.tril[:T, :T] == 0,float('-inf')) # (B, T, T)
    wei = F.softmax(wei, dim=-1) #B, T, T
    wei = self.dropout(wei)
    # perform wieghted aggregation of the values
    v = self.value(x) #(B, T, C)
    out = wei @ v
    return out

class Block(nn.Module):
  # transformer block that combines both computaion and the communication
  def __init__(self, n_embd, n_head):
    super().__init__()
    head_size = n_embd // n_head
    self.sa=MultiHeadAttention(n_head, head_size)
    self.ffwd=FeedForward(n_embd)
    self.ln1=nn.LayerNorm(n_embd)
    self.ln2=nn.LayerNorm(n_embd)

  def forward(self, x):
    x=x+self.sa(self.ln1(x))
    x=x+self.ffwd(self.ln2(x))
    return x

class GPTLanguageModel(nn.Module):#Predict the next character using only the current character.

  def __init__(self):
    super().__init__()
    self.token_embedding_table = nn.Embedding(vocab_size, n_embd) 
    self.position_embedding_table = nn.Embedding(block_size, n_embd)
    self.blocks= nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
    self.ln_f=nn.LayerNorm(n_embd) #final layer norm
    self.lm_head=nn.Linear(n_embd, vocab_size)

  def forward(self, idx, targets=None):
    B, T=idx.shape
    tok_embd=self.token_embedding_table(idx) #( B,T,embbedC)
    pos_embd=self.position_embedding_table(torch.arange(T, device=device))#(T,C)
    x=tok_embd+pos_embd #(B, T, C)
    x=self.blocks(x) #(B, T, C)
    x=self.ln_f(x) #(B, T, C)
    logits=self.lm_head(x)
    if targets is None:
      loss=None
    else:
      B, T, C = logits.shape
      logits = logits.view(B*T, C) # we flatten it into (32,65) because the GPTLanguageModel in the nn.Module takes channel as the second input so we reshape it
      targets = targets.view(B*T)
      loss = F.cross_entropy(logits, targets)
    return logits , loss
  def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
      # crop idx to the last block size
      idx_cond=idx[:, -block_size:]
      #get the predictions 
      logits, loss = self(idx_cond)
      #focus only on the last time step
      logits = logits[:, -1, :] # becomes (B, C) , takes the last character
      #apply softmax to get the probablities
      probs = F.softmax(logits, dim=1) # (B,C)
      #sample from the distribution
      idx_next = torch.multinomial(probs, num_samples=1) #(B,1)
      #append sampled index to the running sequence
      idx = torch.cat((idx, idx_next), dim=1) # (B,T=1)
    return idx

model= GPTLanguageModel()
m= model.to(device)# to load the model into the gpu
# defining a optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
# training loop
for iter in range(max_iter):
  #every once in a while evaluate the  loss on train and val sets
  if iter % eval_interval ==0:
    losses = estimate_loss()
    print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
  #sample a batch of data
  xb, yb=get_batch('train')
  #evaluate the loss
  logits, loss =model(xb, yb)
  optimizer.zero_grad(set_to_none=True)
  loss.backward()
  optimizer.step()
#testing the model 
context=idx= torch.zeros((1,1), dtype=torch.long, device=device)
text  = decode(m.generate(context, max_new_tokens=5000)[0].tolist())
print(text)
with open("generated.txt", "w", encoding="utf-8") as f:
    f.write(text)
