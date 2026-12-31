# Tiresias v1.0.0

Initial public release of TIRESIAS, a tokenizer-free, character-level, encoder-only language model designed for classical philology. It includes the training and architecture code described in the initial paper (CHR 2027).

Later releases live on separate tags. Pin this release if you need to reproduce the paper's results:

```bash
pip install git+https://github.com/princeton-logion/tiresias-model.git@v1.0.0
```

## What's included

**Model**
- `TiresiasModel` and `TiresiasForMaskedLM` head
- `TiresiasConfig` (defaults match the released checkpoint)
- `DataCollatorForMaskedLM` with dynamic masking rate

**Hugging Face integration**
- Importing `tiresias` registers the model with `AutoConfig`, `AutoModel` and `AutoModelForMaskedLM`
- Saved checkpoints include `auto_map` and the modeling code, so they load with `trust_remote_code=True` without installing this package

**Pretrained checkpoint**
- [`tiresias-cum-diacritics`](https://huggingface.co/princeton-logion/tiresias-cum-diacritics): 156M parameters, pretrained approx. 70M words of accented premodern Greek (8th c. BCE to 15th c. CE), with passages of up to 2,048 characters

## Evaluation
The model is evaluated on [178 Byzantine Greek passages](https://huggingface.co/datasets/princeton-logion/emendations-gapfill/blob/main/haubold-papaioannou-psellos-epistulae-2024-mlm.json). Each passage pairs the transmitted reading with an editorial emendation. On this set, Tiresias outperforms existing premodern Greek encoders on reconstruction metrics. See the paper for full results.

## Requirements
Python ≥ 3.9, PyTorch ≥ 2.0, `transformers` ≥ 4.41, `einops` ≥ 0.6, NumPy.

## Notes
- Full documentation forthcoming.
- The released checkpoint covers premodern Greek only. We hope to extend to other premodern languages.

## Citation

Jacob Murel, William Zhao, and Barbara Graziosi, "TIRESIAS: ", Proceedings of the 7th Computational Humanities Research Conference (CHR), January 2027

Please cite this release using `CITATION.cff` or GitHub's "Cite this repository" button.

## License

MIT
