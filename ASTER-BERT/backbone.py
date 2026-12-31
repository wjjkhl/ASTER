import pyarrow.parquet as pq
import torch
from torch.utils.data import TensorDataset
from transformers import AutoTokenizer, DistilBertForSequenceClassification
from transformers.masking_utils import create_bidirectional_mask
from prepare import dataset, weights

BATCH_SIZE, SKIP = 16, .1


class Encoder:
    depth, dim = 6, 768

    def __init__(self, root, device):
        folder = weights(root)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            folder, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
        ).to(device).requires_grad_(False).eval()
        self.blocks = self.model.distilbert.transformer.layer
        assert len(self.blocks) == self.depth and self.model.config.dim == self.dim

    def embed(self, x, valid):
        h = self.model.distilbert.embeddings(x)
        mask = create_bidirectional_mask(config=self.model.config, inputs_embeds=h,
                                         attention_mask=valid.long())
        return h, mask

    def block(self, i, h, mask):
        return self.blocks[i](h, attention_mask=mask)

    def head(self, h):
        m = self.model
        return m.classifier(m.dropout(torch.relu(m.pre_classifier(h[:, 0]))))

    def native(self, x, valid):
        return self.model(input_ids=x, attention_mask=valid.long()).logits

    def dataset(self, root, split, limit=None):
        rows = pq.read_table(dataset(root, split), columns=["sentence", "label"])
        if limit is not None:
            rows = rows.slice(0, limit)
        enc = self.tokenizer(rows["sentence"].to_pylist(), padding="max_length",
                             truncation=True, max_length=128, return_tensors="pt")
        labels = torch.tensor(rows["label"].to_pylist(), dtype=torch.long)
        return TensorDataset(enc.input_ids, enc.attention_mask.bool(), labels)
