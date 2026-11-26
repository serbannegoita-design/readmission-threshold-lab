# Validation notes

Numerical verification and browser checks are recorded here as they are completed. Pending checks are not claimed as passed.

## Numerical checks

- Training completed on the full UCI dataset, with explicit assertions that patients do not overlap between train, validation and test.
- Verification script replays the exported model weights against every held-out input, recomputes the reported metrics, checks 101 threshold endpoints and monotonic counts, tests the constant baseline's ranking behavior, and checks linked local assets.

## Browser and chat checks

- Chrome opened the local website and rendered the measured default results: sensitivity 43.2%, precision 16.6%, and 1,259 missed readmissions at 12%.
- Chrome keyboard checks passed at 0%: 20,157 flags, all 2,216 readmissions caught, precision 11.0%.
- Chrome keyboard checks passed at 100%: no flags, all 2,216 readmissions missed, precision displayed as N/A.
- At 50%, the exhibit correctly showed two flags and no caught readmissions; the fixed evaluation table retained the validation-selected results.
- GitHub Pages deployment succeeded, and the public site loaded in Chrome.
- The WebGPU model loaded successfully on this Chrome device. Its data-source answer correctly identified the UCI/UC Irvine repository.
- The first baseline-comparison answer was vague and unsupported ("lower than expected"). It was not accepted as a correct result. The guide was shortened for inference, relevant factual evidence was emphasized, and conservative checks were added for the three assignment question categories. A failed check displays a clearly labeled guide excerpt instead of an unverified model answer.
- GPU inference was moved to a dedicated worker with streaming; the experiment remained navigable while chat inference ran.
- Responsive layout and the final baseline/external-dataset answer checks remain to be verified. The chatbot needs a supported GPU/browser and network access to download model weights. Source review alone does not establish that language-model answers are correct.
