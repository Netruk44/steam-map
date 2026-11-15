"""Inference-only ports preserving the published SegBot/BART pointer computations."""
import torch
from torch import nn
from torch.nn import functional as F


class SegBot(nn.Module):
    def __init__(self, configuration):
        super().__init__()
        c = configuration
        if c['rnn_type'] != 'GRU': raise ValueError('Only the released GRU checkpoint is supported')
        hidden = c['hidden_dim']; dim = c['word_dim']; layers = c['num_rnn_layers']
        self.configuration = c
        width = hidden * (2 if c['is_bi_encoder_rnn'] else 1)
        self.nnEm = nn.Embedding(c['vocabulary_size'], dim)
        # Retain old serialized buffers. Published forward replaces this layer on each input.
        self.bn_inputdata = nn.Module()
        self.bn_inputdata.register_buffer('running_mean', torch.zeros(dim))
        self.bn_inputdata.register_buffer('running_var', torch.ones(dim))
        self.encoder_rnn = nn.GRU(dim, hidden, layers, bidirectional=c['is_bi_encoder_rnn'], batch_first=True)
        self.decoder_rnn = nn.GRU(dim, width, layers, batch_first=True)
        self.nnW1 = nn.Linear(width, width, bias=False)
        self.nnW2 = nn.Linear(width, width, bias=False)
        self.nnV = nn.Linear(width, 1, bias=False)

    def boundaries(self, token_ids):
        embeddings = self.nnEm(token_ids)
        encoder_input = embeddings
        if self.configuration['isbanor'] and embeddings.shape[1] > 1:
            encoder_input = F.batch_norm(embeddings.transpose(1,2), None, None, training=True).transpose(1,2)
        encoded, hidden = self.encoder_rnn(encoder_input)
        directions = 2 if self.configuration['is_bi_encoder_rnn'] else 1
        state = hidden.transpose(0,1).contiguous().view(1, self.configuration['num_rnn_layers'], -1).transpose(0,1).contiguous()
        assert hidden.shape[0] == self.configuration['num_rnn_layers']*directions
        start = 0; ends = []; trace = []
        while start < token_ids.shape[1]:
            output, state = self.decoder_rnn(embeddings[:,start:start+1], state)
            scores = F.selu(self.nnV(F.selu(self.nnW1(encoded[0,start:]) + self.nnW2(output[0,0])))).squeeze(-1)
            if not torch.isfinite(scores).all(): raise ValueError('Non-finite pointer logits')
            end = start + int(scores.argmax())
            trace.append(scores.detach().cpu()); ends.append(end); start = end+1
        return ends, trace


class BartEDU(nn.Module):
    def __init__(self, configuration):
        super().__init__()
        from transformers import BartConfig, BartModel
        self.configuration = configuration
        c = configuration; width = c['hidden_dim']
        if c['decoder_type'] != 'GRU': raise ValueError('Only the released GRU pointer decoder is supported')
        self.encoder_bart = BartModel(BartConfig.from_dict(c['bart_config']))
        # The published object retains a legacy embedding table unused by its BART forward.
        if c.get('unused_embedding_shape'):
            self.nnEm = nn.Embedding(*c['unused_embedding_shape'])
        self.decoder_rnn = nn.GRU(width, width, c['num_rnn_layers'], batch_first=True)
        self.nnW1 = nn.Linear(width, width, bias=False)
        self.nnW2 = nn.Linear(width, width, bias=False)
        self.nnV = nn.Linear(width, 1, bias=False)

    def boundaries(self, token_ids, attention_mask, real_length):
        if token_ids.shape != (1,128): raise ValueError('Released BART pointer requires a 128-position input')
        # The published model uses encoder outputs only; retain its padding and recurrent update order.
        output = self.encoder_bart(input_ids=token_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        encoded = output.encoder_last_hidden_state
        initial = output.encoder_hidden_states[0].view(128,1,768)
        state = initial[-1].unsqueeze(0).repeat(self.configuration['num_rnn_layers'],1,1)
        start = 0; step = 0; ends = []; trace = []
        while start < real_length:
            decoded, state = self.decoder_rnn(encoded, state)
            current = decoded[0,step]
            scores = F.selu(self.nnV(F.selu(self.nnW1(encoded[0,start:]) + self.nnW2(current)))).squeeze(-1)
            if not torch.isfinite(scores).all(): raise ValueError('Non-finite BART pointer logits')
            end = start + int(scores.argmax())
            trace.append(scores.detach().cpu()); ends.append(min(end,real_length-1))
            if end >= real_length-1: break
            start = end+1; step += 1
        return ends, trace
