# Third-party notices

## WANDS (Wayfair ANnotation DataSet)

The product catalog this project reads (categories, product names and
classes) comes from WANDS, the product search relevance dataset Wayfair
published with the paper below. The data files are not committed to this
repository: the catalog is built (`ingest/catalog.py`) from a local copy of
https://github.com/wayfair/WANDS under `data/raw/wands/`. The sales, margin and inventory figures in this
project are simulated over that catalog and are not Wayfair's figures.

Citation:

> Yan Chen, Shujian Liu, Zheng Liu, Weiyi Sun, Linas Baltrunas and Benjamin
> Schroeder. "WANDS: Dataset for Product Search Relevance Assessment."
> Proceedings of the 44th European Conference on Information Retrieval
> (ECIR 2022).

```bibtex
@InProceedings{wands,
  title = {WANDS: Dataset for Product Search Relevance Assessment},
  author = {Chen, Yan and Liu, Shujian and Liu, Zheng and Sun, Weiyi and Baltrunas, Linas and Schroeder, Benjamin},
  booktitle = {Proceedings of the 44th European Conference on Information Retrieval},
  year = {2022},
  numpages = {12}
}
```

WANDS is distributed under the MIT License:

```
MIT License

Copyright (c) 2021 ecir2022

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Wayfair Form 10-K

Answers about the 10-K quote and cite Wayfair's public annual report on Form
10-K for the fiscal year ended December 31, 2025, as filed with the U.S.
Securities and Exchange Commission. This project is independent and is not
affiliated with or endorsed by Wayfair.

## Inter and JetBrains Mono (fonts)

The web page serves two fonts from `web/fonts/`, each with its license file
beside it:

- Inter, Copyright 2016 The Inter Project Authors
  (https://github.com/rsms/inter): `OFL-Inter.txt`.
- JetBrains Mono, Copyright 2020 The JetBrains Mono Project Authors
  (https://github.com/JetBrains/JetBrainsMono): `OFL-JetBrainsMono.txt`.

Both are licensed under the SIL Open Font License, Version 1.1. The files are
the Latin variable-weight subsets published by Fontsource (npm packages
`@fontsource-variable/inter` 5.3.2 and `@fontsource-variable/jetbrains-mono`
5.3.1), unmodified.
