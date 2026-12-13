"""Frozen, independently pretrained CLIP image/text encoder for VGSC."""

import os

import numpy as np


class FrozenCLIPEncoder:
    def __init__(self, model_name="openai/clip-vit-base-patch32", revision=None,
                 device="auto", batch_size=64, long_text="chunk", allow_download=False):
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        import torch
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        if batch_size < 1 or long_text not in ("chunk", "truncate", "error"):
            raise ValueError("Invalid encoder batch size or long-text policy")
        self.torch, self.batch_size, self.long_text = torch, batch_size, long_text
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else (
            "cpu" if device == "auto" else device)
        options = {"local_files_only": not allow_download}
        if revision:
            options["revision"] = revision
        self.model = CLIPModel.from_pretrained(model_name, **options)
        self.model.eval().requires_grad_(False).to(self.device)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name, **options)
        self.processor = CLIPImageProcessor.from_pretrained(model_name, **options)
        self.model_name, self.revision = model_name, self.model.config._commit_hash
        self.max_tokens = self.model.config.text_config.max_position_embeddings
        self.metadata = {
            "model": model_name, "revision": self.revision,
            "device": self.device, "dtype": "float32", "batch_size": batch_size,
            "frozen": all(not p.requires_grad for p in self.model.parameters()),
            "eval_mode": not self.model.training,
            "text_max_tokens_including_special": self.max_tokens,
            "long_text_policy": long_text,
            "chunk_pooling": "content-token-count weighted mean of projected chunk embeddings; cosine normalization afterward",
            "image_preprocessing": self.processor.to_dict(),
        }

    def encode_texts(self, texts):
        """Preserve long explanations by encoding all nonoverlapping BPE chunks.

        Chunk pooling is an explicit implementation choice for CLIP's limited
        context, not an extra propagation or confidence weighting mechanism.
        Single-chunk explanations use the ordinary projected CLIP embedding.
        """
        capacity = self.max_tokens - 2  # BOS and EOS occupy two positions.
        chunks, owners, counts, audits = [], [], [], []
        for owner, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Every explanation must be nonempty text")
            ids = self.tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
            if not ids:
                raise ValueError("Explanation has no content tokens")
            total = len(ids)
            if total > capacity and self.long_text == "error":
                raise ValueError(f"Explanation {owner} has {total} tokens, exceeding {capacity}")
            if self.long_text == "truncate":
                ids = ids[:capacity]
            spans = [ids[i:i + capacity] for i in range(0, len(ids), capacity)]
            for span in spans:
                chunks.append([self.tokenizer.bos_token_id, *span, self.tokenizer.eos_token_id])
                owners.append(owner)
                counts.append(len(span))
            audits.append({"content_tokens": total, "encoded_tokens": len(ids), "chunks": len(spans)})
        features = []
        with self.torch.inference_mode():
            for start in range(0, len(chunks), self.batch_size):
                part = chunks[start:start + self.batch_size]
                ids = self.torch.full((len(part), self.max_tokens), self.tokenizer.pad_token_id,
                                      dtype=self.torch.long, device=self.device)
                mask = self.torch.zeros_like(ids)
                for row, sequence in enumerate(part):
                    ids[row, :len(sequence)] = self.torch.tensor(sequence, device=self.device)
                    mask[row, :len(sequence)] = 1
                encoded = self.model.get_text_features(input_ids=ids, attention_mask=mask)
                features.append(encoded.float().cpu().numpy())
        chunk_features = np.concatenate(features)
        pooled = np.zeros((len(texts), chunk_features.shape[1]), dtype=np.float64)
        lengths = np.zeros(len(texts), dtype=np.int64)
        np.add.at(pooled, owners, chunk_features * np.asarray(counts)[:, None])
        np.add.at(lengths, owners, counts)
        return (pooled / lengths[:, None]).astype(np.float32), audits

    def encode_images(self, paths):
        """Encode supplied sampled original frames in their temporal order."""
        from PIL import Image

        if not paths:
            raise ValueError('At least one sampled image is required')
        batches = []
        for start in range(0, len(paths), self.batch_size):
            images = []
            for path in paths[start:start + self.batch_size]:
                with Image.open(path) as source:
                    images.append(source.convert('RGB'))
            inputs = self.processor(images=images, return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                vectors = self.model.get_image_features(**inputs)
            batches.append(vectors.float().cpu().numpy())
        return np.concatenate(batches)

    def encode_video(self, path, expected_frames):
        """Decode every original frame in order; do not resample by FPS."""
        import cv2
        from PIL import Image

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        info = {"reported_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                "actual_fps": float(capture.get(cv2.CAP_PROP_FPS)),
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}
        batches, images = [], []
        count = 0
        def flush():
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                vectors = self.model.get_image_features(**inputs)
            batches.append(vectors.float().cpu().numpy())
            images.clear()
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                count += 1
                if count > expected_frames:
                    raise ValueError(f"{path.name}: decoded more than {expected_frames} expected frames")
                images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if len(images) == self.batch_size:
                    flush()
            if images:
                flush()
        finally:
            capture.release()
        if count != expected_frames:
            raise ValueError(f"{path.name}: decoded {count} frames, expected {expected_frames}")
        info["decoded_frames"] = count
        return np.concatenate(batches), info
