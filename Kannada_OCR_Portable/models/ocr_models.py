import unicodedata
import torch
import torch.nn as nn
from transformers import VisionEncoderDecoderModel, TrOCRConfig, TrOCRForCausalLM

def build_trocr_model(kn_tok):
    base = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
    dec_cfg = TrOCRConfig(
        vocab_size=len(kn_tok), d_model=512, decoder_layers=6, decoder_attention_heads=8,
        decoder_ffn_dim=2048, max_position_embeddings=64, dropout=0.1, attention_dropout=0.1,
        activation_function="gelu", decoder_start_token_id=kn_tok.bos_token_id,
        pad_token_id=kn_tok.pad_token_id, eos_token_id=kn_tok.eos_token_id,
        use_cache=True, is_decoder=True, add_cross_attention=True,
        cross_attention_hidden_size=base.encoder.config.hidden_size,
    )
    model = VisionEncoderDecoderModel(encoder=base.encoder, decoder=TrOCRForCausalLM(dec_cfg))
    for cfg in (model.config, model.generation_config):
        cfg.decoder_start_token_id = kn_tok.bos_token_id
        cfg.pad_token_id = kn_tok.pad_token_id
        cfg.eos_token_id = kn_tok.eos_token_id
    model.config.vocab_size = len(kn_tok)
    model.generation_config.max_new_tokens = 38
    return model

def decode_trocr_ids(gen_ids, kn_tok):
    spec = set(kn_tok.all_special_tokens)
    out = []
    for g in gen_ids:
        toks = [t for t in kn_tok.convert_ids_to_tokens(g.tolist()) if t not in spec]
        out.append(unicodedata.normalize("NFC", "".join(toks)))
    return out

class CRNN(nn.Module):
    def __init__(self, num_classes=83):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, (4, 1), padding=0), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, dropout=0.2)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(512, num_classes)
    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)
        seq, _ = self.rnn(f)
        return self.fc(self.drop(seq))

def ctc_greedy_decode(logits, in_lens, idx2char):
    preds_idx = logits.argmax(dim=-1).cpu().numpy()
    out = []
    for b in range(preds_idx.shape[1]):
        prev, chars = -1, []
        for t in range(int(in_lens[b])):
            c = int(preds_idx[t, b])
            if c != 0 and c != prev:
                chars.append(idx2char[c])
            prev = c
        out.append(unicodedata.normalize("NFC", "".join(chars)))
    return out
