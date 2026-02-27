from pyarrow import parquet as pq
from dataset import list_parquet_files, LOCAL_DIR
from collections import deque
import torch
from tokenizer import DummyTokenizer, BPETokenizer



class SinglePathDataloader:
    def __init__(self, file_path, batch_size=32, context_length=32, tokenizer_batch_size=32, document_state_dict=None):
        self.file_path = file_path
        self.batch_size = batch_size   
        self.context_length = context_length
        self.tokenizer = BPETokenizer.from_pretrained("gpt2")      
        self.tokenizer_batch_size = tokenizer_batch_size
        self.bos_token = self.tokenizer.bos_token_id
        self.device = "cuda"
        self.use_cuda_optim  = self.device == "cuda"
        self.token_buffer = deque()
        self.document_state_dict = document_state_dict or {}
        
    
    def document_batches(self):
        """infinite generator of document batches"""
        parquet_paths = list_parquet_files(self.file_path)
        pq_idx  = self.document_state_dict.get("pq_idx", 0)
        rg_idx = self.document_state_dict.get("rg_idx", 0)
        epoch = self.document_state_dict.get("epoch", 0)
        first_time = True
        while True:
            if not first_time:
                pg_idx = 0
                rg_idx = 0
            while pq_idx < len(parquet_paths):
                parquet_file = pq.ParquetFile(parquet_paths[pq_idx])
                while rg_idx < parquet_file.num_row_groups:
                    rg = parquet_file.read_row_group(rg_idx)
                    texts = rg.column('text').to_pylist()
                    for j in range(0, len(texts), self.tokenizer_batch_size):
                        yield texts[j: j + self.tokenizer_batch_size], (pq_idx, rg_idx, epoch)
                    rg_idx += 1
                pq_idx += 1
            first_time = False
            epoch += 1

    
    def __iter__(self):
        """
        Two things in this function.
        a) This function doesn't really care about how the batches come in. 
        It doesn't know it's operating in a distributed 
        """
        needed_tokens = (self.batch_size * self.context_length) + 1
        batches =  self.document_batches()
        pq_idx, rg_idx, epoch = 0, 0, 1
        while len(self.token_buffer) < needed_tokens:
            texts, (pq_idx, rg_idx, epoch) = next(batches)
            token_list = self.tokenizer.encode(texts, prepend=self.bos_token, num_threads=4) # prepend and num_threads are dummy args
            for tokens in token_list:
                self.token_buffer.extend(tokens)
        tokens = [self.token_buffer.popleft() for i in range(needed_tokens)]
        scratch = torch.tensor(tokens, dtype=torch.long, pin_memory=self.use_cuda_optim)

        inputs = scratch[:-1]
        targets = scratch[1:]

        inputs = inputs.view(self.batch_size, self.context_length).to(device=self.device, non_blocking=self.use_cuda_optim)
        targets = targets.view(self.batch_size, self.context_length).to(device=self.device, non_blocking=self.use_cuda_optim)
        state_dict = {
            "pq_idx": pq_idx,
            "rg_idx": rg_idx,
            "epoch": epoch}
        yield inputs, targets, state_dict
if __name__ == "__main__":
    dl = SinglePathDataloader(LOCAL_DIR)
    # print 2 batches
    a = next(iter(dl))
    b = next(iter(dl))
    print("Batch 1 - Inputs shape:", a[0].shape, "Targets shape:", a[1].shape)
    print("Batch 2 - Inputs shape:", b[0].shape, "Targets shape:", b[1].shape)
    print("First 10 input tokens of Batch 1:", a[0][0][:10])
    print("First 10 target tokens of Batch 1:", a[1][0][:10])
    print("First 10 input tokens of Batch 2:", b[0][0][:10])
    print("First 10 target tokens of Batch 2:", b[1][0][:10])
    # # iterate through dataloader
    # for inputs, targets in dl:
    #     print("Inputs shape:", inputs.shape)
    #     print("Targets shape:", targets.shape)