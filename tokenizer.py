import tiktoken

SPECIAL_TOKENS = [
    "<BOS>",  # Beginning of sequence
    "<UNK>",  # Unknown token
]

class DummyTokenizer:
    """Placeholder tokenizer class, that assigns ascending indices to each token. 
    Useful as a placeholder, and testing if data loading is happening correctly"""
    def __init__(self):
        self._counter = 0
        self.bos_token_id = -1  # Dummy value

    def encode(self, text_batch, **kwargs):
        """Placeholder encode method."""
        tokenized = []
        for text in text_batch:
            words = text.split()
            tokens = []
            for _ in words:
                tokens.append(self._counter)
                self._counter += 1
            tokenized.append(tokens)
        return tokenized

class SplitBySpaceTokenizer:
    """Another simple tokenizer that splits by space and assigns a unique index to each word."""
    def __init__(self):
        self.bos_token_id = 0 # First token is reserved for beginning of sequence

    @classmethod
    def train_using_iterator(cls, text_iterator):
        """Train the tokenizer using an iterator of text batches."""
        vocab = {}
        for text_batch in text_iterator:
            for text in text_batch:
                words = text.split()
                for word in words:
                    if word not in vocab:
                        vocab[word] = len(vocab)
        tokenizer = cls()
        tokenizer.vocab = vocab
        for token in SPECIAL_TOKENS:
            if token not in tokenizer.vocab:
                tokenizer.vocab[token] = len(tokenizer.vocab)
        return tokenizer
    
    def encode(self, text_batch):
        """Encode a batch of text using the vocabulary."""
        tokenized = []
        for text in text_batch:
            words = text.split()
            tokens = []
            for word in words:
                if word in self.vocab:
                    tokens.append(self.vocab[word])
                else:
                    tokens.append(self.vocab.get("<UNK>", -1))  # Use <UNK> token if unknown
            tokenized.append(tokens)
        return tokenized
    
    def decode(self, token_batch):
        """Decode a batch of token lists back into text."""
        inv_vocab = {v: k for k, v in self.vocab.items()}
        decoded = []
        for tokens in token_batch:
            words = [inv_vocab.get(token, "<UNK>") for token in tokens]
            decoded.append(" ".join(words))
        return decoded


class BPETokenizer:
    def __init__(self, enc, bos_token):
        self.enc = enc
        self.bos_token = bos_token
        self.bos_token_id = enc.encode_single_token(bos_token)

    @classmethod
    def from_pretrained(cls, encoding_name):
        enc = tiktoken.get_encoding(encoding_name)
        return cls(enc, "<|endoftext|>")
    
    def encode(self, text, prepend=None, num_threads=8):
        """Encode a batch of text using the BPE tokenizer."""
    
        if isinstance(text, str):
            text = [text]
        ids = self.enc.encode_batch(text, num_threads=num_threads)
        if prepend is not None:
            for id_row in ids:
                id_row.insert(0, prepend)
        return ids
    
    def decode(self, tokens_batch):
        """Decode a batch of token lists back into text."""
        
        return [self.enc.decode(tokens) for tokens in tokens_batch]


def get_vocab_size(encoding_name: str) -> int:
    """
    Calculates the total vocabulary size for a given tiktoken encoding.

    Args:
        encoding_name: The name of the encoding (e.g., 'gpt2', 'cl100k_base').

    Returns:
        The total vocabulary size (number of mergeable tokens + number of special tokens).
    """
    enc = tiktoken.get_encoding(encoding_name)
    
    # The number of standard tokens
    num_mergeable_tokens = len(enc._mergeable_ranks)
    
    # The number of special tokens (e.g., <|endoftext|>)
    num_special_tokens = len(enc._special_tokens)
    
    # The total vocabulary size
    total_vocab_size = num_mergeable_tokens + num_special_tokens
    
    return total_vocab_size



if __name__ == "__main__":    # Example usage of the tokenizers
    text_batch = ["Hello world", "This is a test"]
    
    bpe = BPETokenizer.from_pretrained("gpt2")
    print("BPE Tokenizer:")
    print("Encoded:", bpe.encode(text_batch))
    print("Decoded:", bpe.decode(bpe.encode(text_batch)))
    print(get_vocab_size("gpt2"))