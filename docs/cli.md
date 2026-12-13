# Command line

```bash
semkernels list
semkernels download-nltk
semkernels config init mine.json --from default
semkernels tune  data.csv --config mine.json --save best.json
semkernels cv    data.csv --config best.json
semkernels gram  data.csv --method tsk --set text_kernel=dsk --set n_topics=40 --out K.npy
semkernels cv    data.csv --method twk --set n_topics=20 --classifier xgb
```

`data.csv` needs a `text` column, plus a `label` column for `cv` and `tune`
(`--text-col`, `--label-col`). A plain text file with one document per line also
works for `gram`. `--set` overrides a kernel parameter; dotted keys reach
nested ones (`--set kernel_params.n=3`).

Run `semkernels <command> --help` for every option.
