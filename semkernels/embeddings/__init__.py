# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Document embeddings for the embedding parts of STK and TWK.

* :mod:`.word2vec`    - gensim Word2Vec mean vectors (``semkernels[gensim]``)
* :mod:`.transformer` - BERT-family fine-tuning and pooled embeddings
                        (``semkernels[transformers]``)

Imported lazily so the core package needs neither gensim nor torch.
"""
