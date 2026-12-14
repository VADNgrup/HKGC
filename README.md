# HKGC: Historical Knowledge Graph Construction

Research repository of **VADNgrup** for **Historical Knowledge Graph Construction**, **Entity Deduplication**, and **Knowledge Graph--based Retrieval-Augmented Generation (KG-RAG)**.

- **Branches:** [`main`](https://github.com/VADNgrup/HKGC/tree/main) (repository summary) · [`2026-ndakg`](https://github.com/VADNgrup/HKGC/tree/2026-ndakg) (IEEE-RIVF 2026 release) · [`tam-ndakg`](https://github.com/VADNgrup/HKGC/tree/tam-ndakg) (TAMA & thesis benchmarks)
- **Contact:** `ngo19012005@gmail.com`

---

## Publications & Thesis (2026)

- **IEEE-RIVF 2026 (Accepted):** Anh D. Nguyen, Tam T. Ngo, and O. D. A. Prima, *"Node Deduplication--Aware Knowledge Graph Construction in Simple Historical Retrieval-Augmented Generation Systems,"* in *Proceedings of the IEEE-RIVF International Conference on Computing and Communication Technologies (RIVF)*, 2026.
  [Google Scholar — Anh D. Nguyen](https://scholar.google.com/citations?hl=en&user=HZq1BoYAAAAJ) · [Tam T. Ngo](https://scholar.google.com/citations?hl=en&user=VFzbBX0AAAAJ&hl=en) · [O. D. A. Prima](https://scholar.google.com/citations?hl=en&user=oKZ_SZcAAAAJ) · [Accepted Papers](https://rivf2026.org/accepted-papers.html) · [Release Branch (`2026-ndakg`)](https://github.com/VADNgrup/HKGC/tree/2026-ndakg)
- **Undergraduate Thesis (UET--VNU Hanoi, 2026) — TAMA:** Tam T. Ngo, *"Node Deduplication for Historical Knowledge Graph Construction in Retrieval-Augmented Generation,"* supervised by Assoc. Prof. Dr. Nguyen Ngoc Hoa.
  [Branch (`tam-ndakg`)](https://github.com/VADNgrup/HKGC/tree/tam-ndakg)

---

## Component Documentation

- [`adnkg/readme.md`](./adnkg/readme.md) — TAMA & NDAKG/CRA architecture, directory structure, key results, environment setup, and reproduction guide.
- [`adnkg/dataset/readme.md`](./adnkg/dataset/readme.md) — VNXXE & VnXX3045 benchmark schemas, dataset statistics, and preparation scripts.
- [`adnkg/src/reproduce/README.md`](./adnkg/src/reproduce/README.md) — Experiment scripts, ablation/sensitivity sweeps, Q&A evaluation, and figure generators.

---

## Citation

If you use this codebase, TAMA, or the VNXXE benchmark in your research, please cite:

```bibtex
@inproceedings{nguyen2026ndakg,
  author    = {Nguyen, Anh D. and Ngo, Tam T. and Prima, O. D. A.},
  title     = {Node Deduplication--Aware Knowledge Graph Construction in Simple Historical Retrieval-Augmented Generation Systems},
  booktitle = {Proceedings of the IEEE-RIVF International Conference on Computing and Communication Technologies (RIVF)},
  year      = {2026},
  note      = {Accepted at RIVF 2026, publicly listed by the conference},
  url       = {https://rivf2026.org/accepted-papers.html}
}
```

---

## License & Attribution

- Source code is released under the [MIT License](./LICENSE) (Copyright (c) 2026 VADNgrup).
- Historical passage texts in `VNXXE` and `VnXX3045` originate from Vietnamese Wikipedia articles and remain subject to Wikipedia/Wikimedia CC BY-SA attribution requirements.
