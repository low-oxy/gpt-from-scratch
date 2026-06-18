import torch
import torch.nn as nn
from torch.nn import functional as F
device = 'cuda' if torch.cuda.is_available() else 'cpu'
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
#try SentencePiece or tiktoken to tokenize
encode= lambda s: [stoi[c] for c in s] #encoder: take a string. output a list odf integers
decode= lambda l: ''.join([itos[i] for i in l]) #decoder: take a list of integers. output a string
print(encode("hii there"))
print(decode(encode("hii there")))
# tokenizing the whole dataset
#use tensorflow lib on this later
data=torch.tensor(encode(text), dtype=torch.long)
print(data.shape, data.dtype)
print(data[:1000])
# spliting the dataset into training and validation dataset
n = int(0.9*len(data)) # 90% to train  rest for validation
train_data= data[:n]
val_data=data[n:]
# Feeding the data to the tranformers and we don't input the whole dataset but chunks of the data(block_size) which are chosen randomly
#block_size=8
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
# create random chunks{called batches} in the chunk so the gpu will process it parallely and increase efficiency
torch.manual_seed(1337)#sets starting point for random number generator in this example it is randint
#batch_size=32 # how many independent sequences will we process in parallel?
#block_size=8 # what is the maximum context length for predictions?
def get_batch(split):
  # generate a small batch of data of inputs X and Y
  data = train_data if split == 'train' else val_data
  ix=torch.randint(len(data)-block_size, (batch_size,))
  x = torch.stack([data[i:i+block_size] for i in ix])
  y = torch.stack([data[i+1:i+block_size+1] for i in ix])
  x, y = x.to(device), y.to(device)
  return x, y
"""
xb, yb =get_batch(batch_size)
print("Inputs:")
print(xb.shape)
print(xb)
print("Inputs:")
print(yb.shape)
print(yb)
for b in range(batch_size):
  for t in range(block_size):
    context = xb[b, :t+1]
    target =yb[b,t]
    print(f"when input is {context.tolist()} the target: {target}")
  """
# we are using the bigram language model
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

class BigramLangauageModel(nn.Module):#Predict the next character using only the current character.
  """Current character
            ↓
      Look up row in table
            ↓
      Get scores for next character
            ↓
      Convert scores to probabilities
            ↓
      Choose next character
            ↓
Repeat
"""
  def __init__(self): # def __init intelisense does the rest
    super().__init__()
    #reach token directly reads off the logits for the next token from a lookup table
    self.token_embedding_table = nn.Embedding(vocab_size, n_embd) #creates a vocab_size X n_embd lookup table where n_embd is the number of embedings
    self.position_embedding_table = nn.Embedding(block_size, n_embd)#positionn of chars get embeddgings too
    #self.sa_head=Head(n_embd)
    #self.sa_heads=MultiHeadAttention(4, n_embd//4) # 4 heads of 8-dimensions self-attention
    #self.ffwd=FeedForward(n_embd)
    self.blocks= nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
    self.ln_f=nn.LayerNorm(n_embd) #final layer norm
    self.lm_head=nn.Linear(n_embd, vocab_size)
  def forward(self, idx, targets=None):
    B, T=idx.shape
    # idx and targets are both (B,T) tensor of integers
    tok_embd=self.token_embedding_table(idx) #( B,T,embbedC) batch B=4 time T=8 channel C=vocab_size 4 sequences 8 characters each 65 possible next chars
    pos_embd=self.position_embedding_table(torch.arange(T, device=device))#(T,C)
    x=tok_embd+pos_embd #(B, T, C)
    #x=self.sa_head(x)#this is one self attentin head
    #x=self.sa_heads(x)
    #x=self.ffwd(x) #(B, T, C)
    x=self.blocks(x) #(B, T, C)
    x=self.ln_f(x) #(B, T, C)
    logits=self.lm_head(x)
    #logits=self.lm_head(tok_embd) #(B, T, vocab_size)
    if targets is None:
      loss=None
    else:
      B, T, C = logits.shape
      logits = logits.view(B*T, C) # we flatten it into (32,65) because the BigramLangauageModel in the nn.Module takes channel as the second input so we reshape it
      targets = targets.view(B*T) # or just wirite -1 and it will guess
      loss = F.cross_entropy(logits, targets)
    return logits , loss
  #this is a general generate function and feeds the whole sequence of characters even tho the model only uses the last one to predict
  def generate(self, idx, max_new_tokens):
    #idx is (B, T) array of indices in the current context i.e the rows u need we take row B and T of the scores in the look up table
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

model= BigramLangauageModel()
m= model.to(device)# to load the model into the gpu
"""
logits, loss = m(xb, yb)
print(logits.shape)
print(loss)  
print(decode(m.generate(idx= torch.zeros((1,1), dtype=torch.long), max_new_tokens=100)[0].tolist()))
"""
# defining a optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
# training loop
"""
batch_size=32
for steps in range(10000):
  #sample a batch of data
  xb, yb = get_batch('train')
  #evaluate the loss
  logits, loss=m(xb, yb)
  optimizer.zero_grad(set_to_none=True)
  loss.backward()
  optimizer.step()
  """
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
