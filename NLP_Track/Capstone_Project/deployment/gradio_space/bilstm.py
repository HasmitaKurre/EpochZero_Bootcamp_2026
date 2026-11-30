
# Create the Bi-LSTM architecture module

import torch

import torch.nn as nn

from torch.nn.utils.rnn import pack_padded_sequence


class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_layers,
        num_classes,
        dropout,
        pad_idx
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.lstm = nn.LSTM(

            input_size=embedding_dim,

            hidden_size=hidden_dim,

            num_layers=num_layers,

            batch_first=True,

            bidirectional=True,

            dropout=dropout if num_layers > 1 else 0

        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim * 2,
            num_classes
        )


    def forward(self, input_ids, lengths):

        embedded = self.embedding(input_ids)

        packed = pack_padded_sequence(

            embedded,

            lengths.cpu(),

            batch_first=True,

            enforce_sorted=False

        )

        _, (hidden, _) = self.lstm(packed)

        hidden = torch.cat(

            (hidden[-2], hidden[-1]),

            dim=1

        )

        hidden = self.dropout(hidden)

        logits = self.fc(hidden)

        return logits
