# Archived sources

SHA-256 digests refer to the original source files, before extraction of the training routines. The archived training code and model were checked against the FITCODE and NET2 manifests. The four dependency files matched the SOURCE manifest. Only relative filenames are listed here.

```text
b5ad6d4df2008b7bc8e280bfe856d1ea536a40017d72d6fb5b035583ebfe701a  network.py
6a97d7997a00a495b58dea504bc7a7b9ce99f2511485c59b06ebf0618ac2e60c  net26.py
f64c66638fd46069032c61fbc1b9a8a6743fb172180d014068d0d43525a91ab4  learn26.py
2d963dd912724e1098d43e52cb5ad01bc502199eae338696813217efab79a126  seal.py
35b747c30cb9b436440e98008a341f9d67497aa2afa1bf17a5395dc490ab197a  fit29.py
84a25497ae29841ab3ca796db2049fa5d5b40363e9c0ca08f03f0922e3ebb9ae  net29.py
```

The portable predictor retains the `dense`, `spatial` and `Outcome` definitions from `network.py`, the variance update `adjust` from `net26.py` and the training definitions in `net29.py`. The trainer retains the seed list in `seal.py`, the initializer from `learn26.py`, and the update loop from `fit29.py`. Historical identifiers remain intact to match the archive. The input feature digest is pinned in the trainer. Each new run records the digest of the archived fit plan for provenance.

## Device selection

The optional CPU path moves the same tensors and pseudorandom sampling calls to the CPU. The two report configurations can be run separately with the original five seeds. The default device and original models are unchanged.
