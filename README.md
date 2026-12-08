# CACCM: Dynamic S-box and Bidirectional Diffusion-ChaCha20 Encryption with Context-Aware Channel Coding and Modulation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963753.svg)](https://doi.org/10.5281/zenodo.24963753)

Source code and reproducibility material for the article
**"[Paper title]"**, submitted to the *International Journal of Intelligent Engineering and Systems (IJIES)*.

The code implements the complete secure image-transmission system and every experiment reported in the paper:

* key- and image-dependent affine-equivalent S-box over GF(2^8) (no PSO, single S-box);
* bidirectional diffusion driven by ChaCha20 keystreams, per-packet nonces, HMAC-SHA256 (encrypt-then-MAC);
* IEEE 802.11n QC-LDPC codes (n = 648, rates 1/2, 2/3, 3/4, 5/6) with normalized min-sum decoding;
* 1,024-byte CRC-32 frames with selective-repeat ARQ;
* MIESM-based adaptive controller (source mode, code rate and modulation);
* AWGN, Rayleigh and Rician channels.

## Files

| File | Content |
|---|---|
| `caccm_v4_1.py` | Complete system, all experiments and the Gradio interface |
| `requirements.txt` | Python packages (versions used for the paper) |
| `run_in_colab.ipynb` | One-click run in Google Colab |
| `LICENSE` | MIT license |
| `CITATION.cff` | How to cite this code |

## How to run

**Google Colab (recommended):** open `run_in_colab.ipynb` in Colab and run all cells. A Gradio link opens the interface.

**Local computer (Python 3.10 or newer):**

```bash
pip install -r requirements.txt
python caccm_v4_1.py
```

Then open the local address printed in the terminal (normally http://127.0.0.1:7860).

### Settings used in the paper

| Input | Value |
|---|---|
| Image | Cameraman (`skimage.data.camera()`), 256 × 256, grayscale |
| Key | `securekey` (public test key) |
| SNR | 10 dB |
| Bit rate | 1 Mbit/s |
| Target BER | 1e-5 |
| Channel | AWGN |
| Rician K-factor | 6 dB |
| Exp. 11 dataset folder | empty (built-in 16-image set) or a folder such as Kodak / USC-SIPI |

## Experiments

| Exp. | Content |
|---|---|
| 1–4 | BER versus SNR, LDPC rates, modulation and channel models |
| 5 | NIST SP 800-22 randomness tests |
| 6 | Security tests: differential, key sensitivity, re-encryption, wrong key, tampering, structured chosen plaintexts (10,000 trials) |
| 7 | Ablation of each security, source and link component |
| 8 | Adaptive-controller evaluation and switching-threshold analysis |
| 9 | Reproducibility: S-box statistics over keys, dispersion over runs, BER confidence intervals |
| 10 | Matched comparison with re-implemented dynamic-S-box baselines and fixed transmission frameworks |
| 11 | Generalization over gray and colour images, 256–1024 px, different textures |

## Reproducibility

* `REPRODUCIBLE_MODE = True` and `MASTER_SEED = 20261130` make every run bit-identical (only timings differ).
* Every run writes `reproducibility_artifact.zip`, which contains the configuration, seeds, derived S-boxes,
  LDPC matrices, controller thresholds, image identifiers, raw BER arrays and per-image / per-trial security
  metrics, with SHA-256 checksums of all files.
* The artifact generated for the paper is attached to the GitHub release and archived on Zenodo: [10.5281/zenodo.24963753](https://doi.org/10.5281/zenodo.24963753).

**Security note:** use only the public test key `securekey` when publishing results. The artifact contains the
S-box derived from the key used in the run.

## Citation

If you use this code, please cite the article (reference will be added after publication) and the archived
software: [10.5281/zenodo.24963753](https://doi.org/10.5281/zenodo.24963753).

## License

MIT License, see `LICENSE`.
